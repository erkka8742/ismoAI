"""Void Crew AI agent: sees the player through the IsmoLink mod, walks between posts.

Runs on the PC whose game it controls (for now this one; later the AI's own PC).
  * POST /telemetry   from the mod: {"type": "player"|"stations", ...} (10 Hz)
  * GET  /actions     for the Ismo bot: what the character can do right now
  * POST /command     from the Ismo bot: one of those actions' command dicts
  * GET  /status      current position, stations, graph size (for debugging)

Navigation is learned from demonstrations: while recording, the user walks
between posts and sits down in each; the position trace becomes a waypoint graph
(nav/<ship>/trace_*.json). "goto" then plans a path over the graph and follows
it closed-loop: turn toward the next waypoint using the measured view direction,
hold W, re-check the position every tick, and at the post look at its chair and
hold the interact key until seated.

Run standalone:  python agent.py      (or ismo.py starts it in-process when
AGENT_URL isn't set). Must run as admin if the game does (Windows drops input
sent from a normal program to an elevated window).
"""
import os
import re
import sys
import json
import math
import time
import random
import glob
import heapq
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:   # standalone run: read .env before game_input reads its settings
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
import game_input as gi

AGENT_BIND = os.environ.get("AGENT_BIND", "127.0.0.1")   # 0.0.0.0 on the AI's own PC
AGENT_PORT = int(os.environ.get("AGENT_PORT", "8766"))
# Shared secret for /command when the agent listens on the network (same value in the
# bot's .env). Empty = no check (fine while it only listens on 127.0.0.1).
AGENT_TOKEN = os.environ.get("AGENT_TOKEN", "")
NAV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nav")
CALIB_FILE = os.path.join(NAV_DIR, "calibration.json")

NODE_SPACING = 0.8      # m between waypoints taken from a trace
LINK_RADIUS = 0.9       # m: waypoints from different walks this close get linked
MERGE_RADIUS = 0.4      # m: a repeat walk reuses an existing waypoint this close
MAX_SAMPLE_STEP = 3.5   # m between two samples: more is a teleport (respawn, stand-up), not a walk
AUTO_FLUSH_S = 30       # s: how often passively learned walking is added to the map
MAX_STEP_DY = 0.6       # m: height difference allowed for such a link (no linking floors)
JUMP_RISE = 0.3         # m up between two samples, then down again = a jump arc (one-way links)
STEEP_RATIO = 1.0       # height change per metre walked above this is a drop or a lift, not stairs:
                        # such links only go the way they were recorded (can't walk up a drop)
FINAL_RADIUS = 0.35     # m: post's stand point counts as reached
LOOKAHEAD = 1.2         # m: steer toward the route point this far ahead (pure pursuit)
LOOKAHEAD_RUN = 2.0     # m: same while running (faster -> look further ahead)
NAV_RUN = os.environ.get("NAV_RUN", "1") != "0"   # goto runs (shift) unless NAV_RUN=0
APPROACH_DIST = 1.5     # m: from here on, careful short steps to the post
WALK_SPEED = 3.5        # m/s without shift (used to size the final steps)
FACE_TOLERANCE = 25.0   # deg: walk only when roughly facing the waypoint
EYE_HEIGHT = 1.6        # m above the feet, for aiming at a chair's clicker
STUCK_S = 2.0           # s without getting closer -> try to unstick
HEADING_MIN_MOVE = 0.15 # m between samples to count toward the yaw check (see _check_heading)
HEADING_SAMPLES = 6     # samples that must agree before correcting the yaw
HEADING_SPREAD = 30.0   # deg: max disagreement between those samples
HEADING_FIX_DEG = 45.0  # deg: correct the yaw only when it's off by more than this
HEADING_MIN_SPEED = 0.8 * WALK_SPEED   # m/s: slower = maybe sliding along a wall, don't count
TELEMETRY_HZ_ACTIVE = 10   # mod send rate while recording / walking
TELEMETRY_HZ_LEARN = 5     # while the user walks around the ship (passive map learning)
TELEMETRY_HZ_IDLE = 2      # otherwise (keeps the game's FPS cost low)
SIT_TIMEOUT_S = 4.0

# Idle life: when Ismo has had no task for IDLE_AFTER_S (and nobody is walking him
# around by hand), he strolls to random nearby spots on the map, looks around and
# plays random emotes, until the next command. Not while seated at a post, carrying
# something, at a terminal or in space. IDLE=0 in .env turns it off.
IDLE = os.environ.get("IDLE", "1") != "0"
IDLE_AFTER_S = float(os.environ.get("IDLE_AFTER_S", "25"))   # quiet this long before the first idle action
IDLE_GAP_S = (6.0, 20.0)        # random pause between idle actions
IDLE_AFTER_STOP_S = 120.0       # after "Ismo seis", stay put this long
IDLE_WANDER_M = (3.0, 12.0)     # stroll this far (horizontally, same floor)
IDLE_WEIGHTS = {"wander": 5, "emote": 3, "look": 2}

# --- Shared state (written by the HTTP thread, read by the navigator) ---------

_state_lock = threading.Lock()
player = {}           # latest "player" telemetry (+ "_at": monotonic receive time)
stations = []         # latest station list
ship = ""             # ship name, keys the nav data
_stations_received = False   # asks the mod for the list until it arrives once
_user_walking_until = 0.0    # monotonic time; the user moved recently -> faster telemetry
_tick = threading.Condition()
# After void travel the mod's yaw can stop matching the way W walks (seen ~200° off).
# Navigator._follow measures the real walking direction and stores the difference here;
# every player sample's "yaw" is corrected with it (the mod's value stays in "yaw_raw").
_yaw_offset = 0.0
_yaw_warned = False


def _on_telemetry(msg):
    global ship, stations, _stations_received, _user_walking_until, _prev_sample, _yaw_offset, _yaw_warned
    kind = msg.get("type")
    if kind == "stations":
        _stations_received = True
    if kind == "player" and msg.get("in_hub"):
        msg["on_ship"] = True   # the hub (lobby) is walkable map too, keyed "Hub"
    if kind == "player" and msg.get("ship") and ship and msg["ship"] != ship and _yaw_offset:
        print("[AGENT] Ship changed, dropping the heading correction")
        _yaw_offset = 0.0
    if kind == "player" and msg.get("yaw") is not None:
        raw = msg["yaw"]
        # W walks where the body / rendering camera faces. The camera controller's yaw
        # ("yaw" from the mod) was measured ~42° off that on both PC and Mac, which bent
        # every walk to the left (missing stairs). Seated, the view can turn on its own:
        # keep the controller's yaw there.
        cam_ctl = raw
        main = msg.get("main_cam_yaw")
        body = msg.get("body_yaw")
        if not msg.get("seated"):
            if main is not None and main >= 0:
                raw = main
            elif body is not None:
                raw = body
        msg["yaw_ctl"] = cam_ctl
        msg["yaw_raw"] = raw
        msg["yaw"] = _wrap(raw + _yaw_offset) % 360
        if not _yaw_warned and abs(_wrap(cam_ctl - raw)) > 30 and not msg.get("seated"):
            _yaw_warned = True
            print(f"[AGENT] Mod: camera controller yaw {cam_ctl:.0f}° vs body {body if body is None else round(body)}° / "
                  f"main camera {main if main is None else round(main)}°: steering by the main camera")
    with _state_lock:
        if kind == "player":
            old = player.get("pos")
            if old and msg.get("pos") and msg.get("on_ship") and _hdist(old, msg["pos"]) > 0.05:
                _user_walking_until = time.monotonic() + 2.0
            msg["_at"] = time.monotonic()
            player.clear()
            player.update(msg)
            if msg.get("ship"):
                ship = msg["ship"]
        elif kind == "stations":
            stations = msg.get("stations") or []
            if msg.get("ship"):
                ship = msg["ship"]
    if kind == "player":
        if _prev_sample and msg.get("active", True):
            _learn_socket_spot(_prev_sample, msg)
        if msg.get("active", True):
            _prev_sample = msg
        _maybe_exit_clonetube(msg)
        recorder.sample(msg)
        with _tick:
            _tick.notify_all()


# --- Socket spots: learned from watching you put things in / take them out -------
# When the carried item changes while a socket is under the crosshair, where you stood
# and looked is saved for that socket. Ismo then walks there, looks the same way and
# clicks, instead of searching for the socket with the crosshair.

_spots = {}            # ship -> {socket id: {"pos", "yaw", "pitch"}}
_prev_sample = {}


def _spots_file(ship_name):
    return os.path.join(_ship_dir(ship_name), "socket_spots.json")


def socket_spots(ship_name):
    if ship_name not in _spots:
        try:
            with open(_spots_file(ship_name), encoding="utf-8") as f:
                _spots[ship_name] = json.load(f)
        except (OSError, ValueError):
            _spots[ship_name] = {}
    return _spots[ship_name]


def socket_key(st):
    """A socket's id as the crosshair reports it ("Socket@x,y,z")."""
    chair = st.get("chair", "")
    if chair.startswith("Socket@"):
        return chair
    if chair.startswith("ComputerSocket@"):
        return "Socket@" + chair.split("@", 1)[1]
    return None


def _save_spot(ship_name, sid, sample):
    spots = socket_spots(ship_name)
    spots[sid] = {"pos": [round(c, 3) for c in sample["pos"]], "yaw": round(sample.get("yaw", 0), 2),
                  "pitch": round(sample.get("pitch", 0), 2)}
    try:
        os.makedirs(_ship_dir(ship_name), exist_ok=True)
        with open(_spots_file(ship_name), "w", encoding="utf-8") as f:
            json.dump(spots, f, indent=1)
    except OSError:
        pass


def _learn_map_spot(prev, now):
    """You opened the astral map: save where you stood and looked (unless Ismo did it himself)."""
    if prev.get("terminal_open") or not now.get("terminal_open") or not prev.get("pos") or navigator.busy():
        return
    with _state_lock:
        m = astral_map(stations)
    if not m or not prev.get("hover") or prev.get("hover") != m.get("clicker_name"):
        return
    if _dist(prev["pos"], m["clicker"]) > 4.0:
        return
    _save_spot(prev.get("ship") or ship, "AstralMap", prev)
    print("[AGENT] Learned the spot for the astral map (you opened it)")


def _learn_socket_spot(prev, now):
    """Carried item changed (put in / picked up) with a socket under the crosshair: save the spot."""
    _learn_map_spot(prev, now)
    sid = prev.get("hover_socket")
    if not sid or not prev.get("pos") or bool(prev.get("carrying")) == bool(now.get("carrying")):
        return
    _save_spot(prev.get("ship") or ship, sid, prev)
    what = "put in" if prev.get("carrying") else "took from"
    print(f"[AGENT] Learned the spot for {sid} (you {what} it)")


# --- Clone tube: after spawning (hub or ship), hold F to get out -----------------

CLONETUBE_KEY = "f"
CLONETUBE_HOLD_MAX_S = 5.0    # give up holding after this long
CLONETUBE_RETRY_S = 4.0       # still inside after a try: wait this long before the next
_tube_busy = False
_tube_next_try = 0.0


def _maybe_exit_clonetube(p):
    """Called on every player sample: starts getting out of the clone tube if we're in one."""
    global _tube_busy
    if not p.get("in_clonetube") or _tube_busy or time.monotonic() < _tube_next_try:
        return
    _tube_busy = True
    threading.Thread(target=_exit_clonetube, daemon=True).start()


def _exit_clonetube():
    global _tube_busy, _tube_next_try
    try:
        time.sleep(1.0)                      # let the spawn / area change settle first
        if not snapshot()[0].get("in_clonetube"):
            return
        if not gi.game_in_front():
            print(f"[AGENT] In the clone tube, but '{gi.MOVE_WINDOW}' isn't in front: waiting")
            return
        print("[AGENT] In the clone tube: holding F to get out")
        gi.key_down(CLONETUBE_KEY)
        try:
            end = time.monotonic() + CLONETUBE_HOLD_MAX_S
            while time.monotonic() < end and gi.game_in_front():
                if not snapshot()[0].get("in_clonetube"):
                    print("[AGENT] Out of the clone tube")
                    time.sleep(0.1)
                    return
                time.sleep(0.05)
            print("[AGENT] Still in the clone tube, will try again")
        finally:
            gi.key_up(CLONETUBE_KEY)
    finally:
        _tube_next_try = time.monotonic() + CLONETUBE_RETRY_S
        _tube_busy = False


def snapshot():
    with _state_lock:
        return dict(player), list(stations), ship


def fresh(p, max_age=1.5):
    # 1.5 s: at the idle rate (2/s) a sample can be ~0.5 s old plus network lag.
    return p.get("active") and time.monotonic() - p.get("_at", 0) < max_age


def _ship_dir(name):
    safe = re.sub(r"[^\w.-]+", "_", name or "unknown_ship")
    return os.path.join(NAV_DIR, safe)

# --- Calibration (mouse counts per degree, interact key) -----------------------

calib = {"px_per_deg": None, "interact_key": "e"}


def _load_calib():
    try:
        with open(CALIB_FILE, encoding="utf-8") as f:
            calib.update(json.load(f))
    except (OSError, ValueError):
        pass


def _save_calib():
    os.makedirs(NAV_DIR, exist_ok=True)
    with open(CALIB_FILE, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)


def _next(prev, timeout=0.5):
    """The first telemetry sample newer than `prev` (a sample dict); waits for it."""
    return _wait_new_sample(prev.get("_at", 0) if prev else 0, timeout)


def _wait_new_sample(after, timeout=1.0):
    """Waits for telemetry newer than monotonic time `after`."""
    end = time.monotonic() + timeout
    with _tick:
        while time.monotonic() < end:
            p, _, _ = snapshot()
            if p.get("_at", 0) > after:
                return p
            _tick.wait(0.05)
    return snapshot()[0]


CALIB_VERSION = 2   # bump to force a new measurement after changing calibrate()


def _settle(timeout=1.5):
    """Latest sample once the view has stopped turning."""
    last = _wait_new_sample(time.monotonic(), 1.0)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        p = _wait_new_sample(time.monotonic(), 1.0)
        if abs(_wrap(p.get("yaw", 0) - last.get("yaw", 0))) < 0.3:
            return p
        last = p
    return last


def calibrate():
    """Measures how many mouse counts turn the view one degree (sign included).

    Waits for the view to settle after the move: the game smooths mouse look,
    so a reading right after the move only sees part of the turn.
    """
    p0 = _settle()
    if not fresh(p0):
        raise RuntimeError("ei telemetriaa pelistä")
    results = []
    for counts in (400, -400):
        before = _settle()
        gi.mouse_move(counts, 0)
        after = _settle()
        turned = _wrap(after["yaw"] - before["yaw"])
        if abs(turned) >= 2:
            results.append(counts / turned)
    if not results:
        raise RuntimeError("hiiri ei kääntänyt kameraa (peli ei edessä tai valikko auki?)")
    calib["px_per_deg"] = sum(results) / len(results)
    calib["version"] = CALIB_VERSION
    _save_calib()
    print(f"[AGENT] Calibrated: {calib['px_per_deg']:.2f} mouse counts / degree ({results})")

# --- Debug log of every navigation tick (nav/nav_debug.jsonl, newest run only) ---

_dbg_file = None


def _dbg_open():
    global _dbg_file
    try:
        os.makedirs(NAV_DIR, exist_ok=True)
        _dbg_file = open(os.path.join(NAV_DIR, "nav_debug.jsonl"), "w", encoding="utf-8")
    except OSError:
        _dbg_file = None


def _dbg(event, p, **kw):
    if _dbg_file is None:
        return
    rec = {"t": round(time.monotonic(), 3), "ev": event, "pos": p.get("pos"),
           "yaw": p.get("yaw"), "pitch": p.get("pitch"), "seated": p.get("seated")}
    rec.update({k: (round(v, 2) if isinstance(v, float) else v) for k, v in kw.items()})
    try:
        _dbg_file.write(json.dumps(rec) + "\n")
        _dbg_file.flush()
    except OSError:
        pass

# --- Recorder ----------------------------------------------------------------


_SAMPLE_KEYS = ("t", "pos", "yaw", "pitch", "seated", "on_ship", "in_space", "hover", "hover_parent")


class Recorder:
    """Keeps telemetry samples (+ keys the user holds).

    Two modes: an explicit recording ("aloita nauhoitus") saved as trace_*.json,
    and passive learning: whenever the user walks around the ship on their own,
    the samples are added to the map every AUTO_FLUSH_S and saved as auto_*.json,
    so the map grows to every place the user has been.
    """

    def __init__(self):
        self.on = False
        self.samples = []
        self.auto = []
        self._auto_ship = ""
        self._auto_flush_at = time.monotonic() + AUTO_FLUSH_S
        self._prev_seated = ""

    def start(self):
        self._flush_auto()
        self.samples, self.on = [], True
        print("[AGENT] Recording started")

    def stop(self):
        self.on = False
        p, st, sh = snapshot()
        if len(self.samples) < 10:
            print("[AGENT] Recording too short, discarded")
            return "nauhoitus liian lyhyt"
        path = _save_samples(sh, st, self.samples, "trace")
        n = len(self.samples)
        nav.add_samples(sh, self.samples)
        self.samples = []
        print(f"[AGENT] Recording saved: {path} ({n} samples)")
        return f"tallennettu {n} näytettä"

    def sample(self, p):
        seated = p.get("seated", "")
        rec = {k: p.get(k) for k in _SAMPLE_KEYS}
        if self.on:
            rec["keys"] = gi.keys_held()
            self.samples.append(rec)
            # Learn the interact key: whichever of E/F was held just before sitting down.
            if seated and not self._prev_seated:
                recent = [k for s in self.samples[-15:] for k in s["keys"] if k in ("e", "f")]
                if recent:
                    key = max(set(recent), key=recent.count)
                    if key != calib.get("interact_key"):
                        calib["interact_key"] = key
                        _save_calib()
                        print(f"[AGENT] Interact key learned: {key}")
        elif p.get("on_ship") and not navigator.busy():
            # Passive learning: the user's own movement (never the agent's, which
            # would only repeat the map it already has).
            if p.get("ship") != self._auto_ship:
                self._flush_auto()
                self._auto_ship = p.get("ship")
            rec["keys"] = []
            self.auto.append(rec)
            if time.monotonic() >= self._auto_flush_at or len(self.auto) > 2000:
                self._flush_auto()
        self._prev_seated = seated

    def _flush_auto(self):
        self._auto_flush_at = time.monotonic() + AUTO_FLUSH_S
        samples, self.auto = self.auto, []
        moving = [s for s in samples if s.get("pos") and not s.get("seated")]
        travelled = sum(_dist(a["pos"], b["pos"]) for a, b in zip(moving, moving[1:]))
        if travelled < 3.0 or not self._auto_ship:
            return                     # stood still: nothing new to learn
        _, st, _ = snapshot()
        try:
            _save_samples(self._auto_ship, st, samples, "auto")
        except OSError as e:
            print(f"[AGENT] Could not save learned walk: {e}")
        added = nav.add_samples(self._auto_ship, samples)
        if added:
            print(f"[AGENT] Learned {added} new waypoints from your walking (total {len(nav.nodes)})")


def _save_samples(ship_name, stations_, samples, prefix):
    d = _ship_dir(ship_name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, time.strftime(f"{prefix}_%Y%m%d_%H%M%S.json"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"ship": ship_name, "stations": stations_, "samples": samples}, f)
    return path


recorder = Recorder()

# --- Waypoint graph ------------------------------------------------------------


def _dist(a, b):
    return math.dist(a, b)


CORNER_DEG = 60.0       # a turn sharper than this is a corner (switchback stairs, doorways)
CORNER_REACH = 0.45     # m: steer at the corner itself until this close, then past it
CORNER_SLOW = 2.5       # m: stop running this close before a corner


# Spots Ismo must never walk into, per area: (centre x, y, z, radius m). Only on the
# centre's floor (within AVOID_DY in height), so the deck above/below is unaffected.
# Routes don't use links that cross one, and while walking he never aims through one.
AVOID_ZONES = {
    "PlayerShip": [
        # Bottom deck, starboard stairs up: the flight climbs toward +x (x 4.5 -> 7) and
        # its steps span z -2.6..0.3. Left of them (z > 0.3) is floor up to the wall: a
        # route along the steps' left edge walked him past them into this strip (PC test).
        (5.9, -3.85, 1.0, 0.7),
        (6.0, -3.85, 2.2, 0.8),
        # Further into that corner (where he was stuck on the Mac).
        (6.1, -3.3, 3.3, 1.3),
    ],
}
AVOID_DY = 1.2
AVOID_NEAR_M = 0.7          # route links this close to a zone (beyond its radius) cost more,
AVOID_NEAR_COST = 3.0       # so routes keep off its edge when there's room (wide stairs)
AVOID_STEER_MARGIN = 0.5    # m: while walking, aim lines keep this much more clearance


def _avoid_hit(ship, a, b, margin=0.0):
    """Does the straight line a->b pass through an avoid zone of `ship` (grown by margin)?"""
    for x, y, z, r in AVOID_ZONES.get(ship, ()):
        if min(abs(a[1] - y), abs(b[1] - y)) < AVOID_DY and _seg_dist([x, y, z], a, b) < r + margin:
            return True
    return False


def _avoid_steer(ship, pos, look, margin=AVOID_STEER_MARGIN):
    """Aim point moved sideways off any avoid zone the line pos->look passes near:
    pushed out from the zone's centre by as much as the line intrudes (+ margin)."""
    look = list(look)
    for x, y, z, r in AVOID_ZONES.get(ship, ()):
        if abs(pos[1] - y) >= AVOID_DY:
            continue
        ax, az, bx, bz = pos[0], pos[2], look[0], look[2]
        dx, dz = bx - ax, bz - az
        L = dx * dx + dz * dz
        t = 0.0 if L == 0 else max(0.0, min(1.0, ((x - ax) * dx + (z - az) * dz) / L))
        cx, cz = ax + t * dx, az + t * dz          # closest point of the line to the centre
        ox, oz = cx - x, cz - z
        d = math.hypot(ox, oz)
        want = r + margin
        if d >= want:
            continue
        if d < 1e-3:                               # dead centre: push out sideways (left of the line)
            n = math.hypot(dx, dz) or 1.0
            ox, oz, d = -dz / n, dx / n, 1.0
            push = want
        else:
            push = want - d
        look[0] += ox / d * push
        look[2] += oz / d * push
    return look


def route_corners(pts, seg_len):
    """Distances along the route (m) of its sharp turns. Zero-length (vertical) bits are skipped."""
    out, cum = [], 0.0
    prev_dir, prev_end = None, 0.0
    for i, L in enumerate(seg_len):
        if L > 0.2:
            d = math.degrees(math.atan2(pts[i + 1][0] - pts[i][0], pts[i + 1][2] - pts[i][2]))
            if prev_dir is not None and abs(_wrap(d - prev_dir)) > CORNER_DEG:
                out.append(prev_end)
            prev_dir, prev_end = d, cum + L
        cum += L
    return out


def corner_limited(look_s, prog, corners):
    """Pure pursuit cuts corners; at a sharp one that means walking beside the next
    flight of stairs instead of onto it. Don't look past a corner until it's reached."""
    for c in corners:
        if c > prog + CORNER_REACH:
            return min(look_s, c)
    return look_s


def _hdist(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _seg_dist(p, a, b):
    """Horizontal distance from p to the segment a-b."""
    ax, az, bx, bz = a[0], a[2], b[0], b[2]
    dx, dz = bx - ax, bz - az
    L = dx * dx + dz * dz
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[2] - az) * dz) / L))
    return math.hypot(p[0] - (ax + t * dx), p[2] - (az + t * dz))


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


class NavGraph:
    """Waypoints from the user's walks, linked along each walk and where walks meet.

    Grows incrementally: a new sample far enough from the previous waypoint either
    reuses an existing waypoint within MERGE_RADIUS (repeat walks don't pile up
    points) or becomes a new one. A spatial grid keeps lookups fast as the map grows.
    Links the agent got stuck on are remembered as blocked and avoided.
    """

    CELL = 1.0

    def __init__(self):
        self.ship = None
        self._clear()

    def _clear(self):
        self.sit_spots = {}    # module -> where the user stood and looked when sitting down
        self.nodes = []        # [x, y, z]
        self.edges = {}        # i -> {j: cost}
        self.jump_edges = set()
        self.blocked = set()   # (i, j) pairs, i < j: walked into a wall here
        self.grid = {}         # (cx, cz) -> [node ids]
        self.places = {}       # spoken name -> {"pos", "yaw", "pitch", "hover"}

    # -- named places: a few fixed spots per area (mainly the hub), saved with
    #    "python agent.py --save-place <name>" while standing there --

    def _places_file(self):
        return os.path.join(_ship_dir(self.ship), "places.json")

    def _load_places(self):
        try:
            with open(self._places_file(), encoding="utf-8") as f:
                self.places = json.load(f)
        except FileNotFoundError:
            self.places = {}
        except (OSError, ValueError) as e:
            print(f"[AGENT] Bad places file: {e}")
            self.places = {}

    def save_place(self, name, p):
        self.places[name] = {"pos": p["pos"], "yaw": p.get("yaw", 0), "pitch": p.get("pitch", 0),
                             "hover": p.get("hover", "")}
        os.makedirs(_ship_dir(self.ship), exist_ok=True)
        with open(self._places_file(), "w", encoding="utf-8") as f:
            json.dump(self.places, f, ensure_ascii=False, indent=1)

    # -- loading / growing --

    def reload(self, ship_name=None):
        if ship_name is None:
            ship_name = snapshot()[2]
        self.ship = ship_name
        self._clear()
        files = sorted(glob.glob(os.path.join(_ship_dir(ship_name), "trace_*.json")) +
                       glob.glob(os.path.join(_ship_dir(ship_name), "auto_*.json")),
                       key=os.path.basename)
        # Explicit recordings first, then learned walks: explicit sit spots win.
        files.sort(key=lambda f: not os.path.basename(f).startswith("trace_"))
        for path in files:
            try:
                with open(path, encoding="utf-8") as f:
                    samples = json.load(f)["samples"]
                self._add_trace(samples)
                self._add_sit_spots(samples, override=os.path.basename(path).startswith("trace_"))
            except (OSError, ValueError, KeyError) as e:
                print(f"[AGENT] Bad trace {path}: {e}")
        self._load_blocked()
        self._load_places()
        if self.places:
            print(f"[AGENT] Places in '{ship_name}': {', '.join(self.places)}")
        if self.sit_spots:
            print(f"[AGENT] Sit spots learned for: {', '.join(self.sit_spots)}")
        print(f"[AGENT] Nav graph for '{ship_name}': {len(self.nodes)} waypoints, "
              f"{sum(len(v) for v in self.edges.values()) // 2} links ({len(files)} walks)")

    def add_samples(self, ship_name, samples):
        """Adds a new walk to the loaded map (loads the ship's map first if needed). Returns new waypoints."""
        if self.ship != ship_name:
            self.reload(ship_name)
            return 0           # reload already read the file just saved
        before = len(self.nodes)
        self._add_trace(samples)
        self._add_sit_spots(samples, override=False)
        return len(self.nodes) - before

    def _cell(self, pos):
        return (math.floor(pos[0] / self.CELL), math.floor(pos[2] / self.CELL))

    def near(self, pos, radius, max_dy):
        """Waypoint ids within radius (horizontal) and max_dy (height), closest first."""
        cx, cz = self._cell(pos)
        r = int(math.ceil(radius / self.CELL))
        out = []
        for ix in range(cx - r, cx + r + 1):
            for iz in range(cz - r, cz + r + 1):
                for i in self.grid.get((ix, iz), ()):
                    n = self.nodes[i]
                    d = _hdist(n, pos)
                    if d <= radius and abs(n[1] - pos[1]) <= max_dy:
                        out.append((d, i))
        out.sort()
        return [i for _, i in out]

    def _add(self, pos):
        i = len(self.nodes)
        self.nodes.append([round(c, 3) for c in pos])
        self.edges[i] = {}
        self.grid.setdefault(self._cell(pos), []).append(i)
        # Link to waypoints of other walks right next to it (where walks meet/cross).
        for j in self.near(pos, LINK_RADIUS, MAX_STEP_DY):
            if j != i:
                self._link(i, j)
        return i

    def _link(self, i, j, jump=False, one_way=False):
        if i == j:
            return
        c = _dist(self.nodes[i], self.nodes[j])
        self.edges[i][j] = c
        if not one_way:
            self.edges[j][i] = c
        if jump:
            self.jump_edges.add((min(i, j), max(i, j)))

    def _waypoint_for(self, pos):
        """Existing waypoint within MERGE_RADIUS on the same floor, or a new one."""
        near = self.near(pos, MERGE_RADIUS, MAX_STEP_DY / 2)
        return near[0] if near else self._add(pos)

    @staticmethod
    def _airborne(samples):
        """Indexes of samples in a jump arc (take-off to landing): a rise of more than
        JUMP_RISE to a peak that is above both its neighbours, then down until the height
        stops falling. Walking such a stretch backwards is impossible (you can walk off a
        ledge, not up one), so its links only go the recorded way."""
        ys = [s["pos"][1] if s.get("pos") else None for s in samples]
        out = set()
        for i in range(1, len(ys) - 1):
            a, b, c = ys[i - 1], ys[i], ys[i + 1]
            if a is None or b is None or c is None:
                continue
            if b - a > JUMP_RISE and b - c > 0.1:
                j = i
                while j + 1 < len(ys) and ys[j + 1] is not None and ys[j + 1] < ys[j] - 0.05:
                    j += 1
                out.update(range(i - 1, j + 1))
        return out

    def _add_trace(self, samples):
        last, last_s, jumped = None, None, False
        airborne = self._airborne(samples)
        in_air = False
        for k, s in enumerate(samples):
            walking = s.get("pos") and s.get("on_ship") and not s.get("in_space") and not s.get("seated")
            broken = last_s is not None and (s["t"] - last_s["t"] > 1.0 or
                                             (s.get("pos") and _dist(s["pos"], last_s["pos"]) > MAX_SAMPLE_STEP))
            if not walking or broken:
                # Break the chain: seated, EVA, a gap in the data, or a teleport (respawn, stand-up).
                last, jumped = None, False
                in_air = k in airborne
                last_s = s if walking else None
                if walking:
                    last = self._waypoint_for(s["pos"])
                continue
            last_s = s
            jumped = jumped or "space" in s.get("keys", [])
            in_air = in_air or k in airborne
            if last is None:
                last = self._waypoint_for(s["pos"])
            elif _dist(self.nodes[last], s["pos"]) >= NODE_SPACING:
                n = self._waypoint_for(s["pos"])
                a, b = self.nodes[last], self.nodes[n]
                steep = abs(b[1] - a[1]) > max(MAX_STEP_DY, STEEP_RATIO * _hdist(a, b))
                self._link(last, n, jumped, one_way=steep or in_air)
                last, jumped = n, False
                in_air = k in airborne

    def _add_sit_spots(self, samples, override):
        """From each sit-down: the last standing sample with the crosshair on a clicker
        (position + view direction). Explicit recordings override learned ones."""
        for i in range(1, len(samples)):
            module = samples[i].get("seated")
            if not module or samples[i - 1].get("seated"):
                continue
            if module in self.sit_spots and not override:
                continue
            for s in reversed(samples[max(0, i - 15):i]):
                if "clicker" in (s.get("hover") or "").lower() and s.get("pos"):
                    self.sit_spots[module] = {"pos": s["pos"], "yaw": s["yaw"], "pitch": s.get("pitch", 0)}
                    break

    # -- blocked links --

    def _blocked_file(self):
        return os.path.join(_ship_dir(self.ship), "blocked.json")

    def _load_blocked(self):
        """Blocked links are stored by position (ids change when the map is rebuilt)."""
        try:
            with open(self._blocked_file(), encoding="utf-8") as f:
                pairs = json.load(f)
        except (OSError, ValueError):
            return
        for a, b in pairs:
            ia, ib = self.near(a, 0.3, 0.3), self.near(b, 0.3, 0.3)
            if ia and ib:
                self.blocked.add((min(ia[0], ib[0]), max(ia[0], ib[0])))

    def block(self, i, j):
        """Marks a link as impassable (walked into a wall there) and saves it."""
        self.blocked.add((min(i, j), max(i, j)))
        pairs = [[self.nodes[a], self.nodes[b]] for a, b in self.blocked]
        try:
            os.makedirs(_ship_dir(self.ship), exist_ok=True)
            with open(self._blocked_file(), "w", encoding="utf-8") as f:
                json.dump(pairs, f)
        except OSError:
            pass

    # -- planning --

    def nearest(self, pos, max_dist=2.5):
        ids = self.near(pos, max_dist, 1.2)
        return ids[0] if ids else None

    def path(self, start_pos, goal_pos):
        """Waypoints ({"pos", "id", "jump"}) from start to goal (goal itself appended), or None."""
        s, g = self.nearest(start_pos), self.nearest(goal_pos, 3.0)
        if s is None or g is None:
            return None
        dist, prev, heap = {s: 0.0}, {}, [(0.0, s)]
        while heap:
            d, i = heapq.heappop(heap)
            if i == g:
                break
            if d > dist.get(i, 1e18):
                continue
            for j, c in self.edges[i].items():
                if (min(i, j), max(i, j)) in self.blocked:
                    continue
                if _avoid_hit(self.ship, self.nodes[i], self.nodes[j]):
                    continue
                if _avoid_hit(self.ship, self.nodes[i], self.nodes[j], AVOID_NEAR_M):
                    c *= AVOID_NEAR_COST
                nd = d + c
                if nd < dist.get(j, 1e18):
                    dist[j], prev[j] = nd, i
                    heapq.heappush(heap, (nd, j))
        if g not in dist:
            return None
        ids = [g]
        while ids[-1] != s:
            ids.append(prev[ids[-1]])
        ids.reverse()
        pts = [{"pos": self.nodes[i], "id": i,
                "jump": k > 0 and (min(ids[k - 1], i), max(ids[k - 1], i)) in self.jump_edges}
               for k, i in enumerate(ids)]
        pts.append({"pos": list(goal_pos), "id": None, "jump": False})
        return pts


nav = NavGraph()

# --- Stations ------------------------------------------------------------------

TARGET_TYPES = {
    "helm": ("helm", "pilot"),
    "turret": ("turret", "weapon", "gun"),
    "fabricator": ("fabricator",),
    "map": ("map", "astral", "nav"),
}


TARGET_LABELS = {"helm": "ruori (pilotin paikka)", "turret": "tykki",
                 "fabricator": "valmistin", "map": "tähtikartta"}


def station_key(st):
    return st.get("module") or st.get("chair") or ""


LAUNCH = "@launch"   # hub: "any free chair that takes the crew to the ship"
NEAREST = "@nearest"  # "Ismo istumaan": the nearest free chair, by walking distance


TERMINAL_REACH = 1.1   # m from a terminal's screen to stand at when using it


def terminals(sts):
    """Hub: the personal loadout terminals (their screen's click target)."""
    return [s for s in sts if s.get("kind") == "terminal" and s.get("clicker")]


HOMUNCULUS_REACH = 1.2   # m from the homunculus / computer socket to stand at


def homunculi(sts):
    """Ship: homunculi that aren't in the central computer yet."""
    return [s for s in sts if s.get("kind") == "homunculus" and not s.get("in_computer")]


def computer_sockets(sts):
    return [s for s in sts if s.get("kind") == "computer_socket"]


def _is_missile(type_name, name):
    """Launchable payloads ("Payload" carryables): missiles, torpedoes..."""
    return "payload" in (type_name or "").lower() or "missile" in (name or "").lower()


def fabricator_sockets(sts):
    return [s for s in sts if s.get("kind") == "fabricator_socket"]


def launcher_sockets(sts):
    return [s for s in sts if s.get("kind") == "launcher_socket"]


def shelf_sockets(sts):
    return [s for s in sts if s.get("kind") == "shelf_socket"]


def carrying_missile(p):
    return bool(p.get("carrying")) and _is_missile(p.get("carrying_type"), p.get("carrying"))


def missile_source(sts, near):
    """The nearest missile to `near` waiting in the fabricator or on a shelf, or None.
    A shelf missile only counts when a launcher slot is free (shelf to shelf is pointless)."""
    free_launcher = any(not s.get("full") for s in launcher_sockets(sts))
    loose = [s for s in sts if s.get("kind") == "loose_missile"]
    srcs = [s for s in fabricator_sockets(sts) + loose + (shelf_sockets(sts) if free_launcher else [])
            if s.get("full") and _is_missile(s.get("held_type"), s.get("held"))]
    return min(srcs, key=lambda s: _dist(s["pos"], near)) if srcs else None


def missile_target(sts, near, from_shelf=False):
    """Where a missile goes: the empty launcher slot nearest `near` (where it was picked up);
    if every launcher is loaded, the empty shelf slot nearest the closest launcher
    (not when the missile came from a shelf)."""
    empty_l = [s for s in launcher_sockets(sts) if not s.get("full")]
    if empty_l:
        return min(empty_l, key=lambda s: _dist(s["pos"], near))
    if from_shelf:
        return None
    empty_s = [s for s in shelf_sockets(sts) if not s.get("full")]
    if not empty_s:
        return None
    launchers = launcher_sockets(sts)
    ref = min(launchers, key=lambda s: _dist(s["pos"], near))["pos"] if launchers else near
    return min(empty_s, key=lambda s: _dist(s["pos"], ref))


def astral_map(sts):
    return next((s for s in sts if s.get("kind") == "astral_map"), None)


def exit_vector_needed(sts):
    """The astral map's button currently says "set escape vector" (in a sector, not set yet)."""
    m = astral_map(sts)
    return bool(m and m.get("map_state") == "PlotVector")


_mod_action = None      # one UI action for the mod, sent with the next telemetry reply


JUMP_LEVER_HOLD_S = 12.0   # the jump lever is slow: it fires at 90 % of its travel; 4 s wasn't enough


def helm_info(sts):
    return next((s for s in sts if s.get("kind") == "helm"), None)


JUMP_IDLE_STATES = ("VoidJumpInactive", "VoidJumpExitVectorSet", "")
JUMP_SEAT_S = 10.0       # s to stay in the pilot seat after pulling the jump lever
LIGHTSPEED_WAIT_S = 600     # max wait in the pilot seat for the crew / charge / destination


def lightspeed_blockers(sts):
    """Why the jump lever can't be pulled yet (Finnish, for the log), [] when ready."""
    h, vd = helm_info(sts), void_drive(sts)
    out = []
    if h is None:
        return ["ruoria ei löydy"]
    if h.get("seated_count", 0) < h.get("players", 1):
        out.append(f"kaikki eivät istu ({h.get('seated_count', 0)}/{h.get('players', 1)})")
    levers = void_levers(sts)
    if levers and not all(l.get("charging") for l in levers):
        out.append(f"latausvipuja vedetty {sum(1 for l in levers if l.get('charging'))}/{len(levers)}")
    return out


def gravity_scoops(sts):
    return [s for s in sts if s.get("kind") == "gravity_scoop"]


def void_drive(sts):
    return next((s for s in sts if s.get("kind") == "void_drive"), None)


def void_levers(sts):
    return [s for s in sts if s.get("kind") == "void_lever"]


def drives_need_charging(sts):
    """True when the void drive isn't full and not every engine is charging."""
    vd = void_drive(sts)
    if vd is None or vd.get("charge", 0) >= 1.0:
        return False
    levers = void_levers(sts)
    return bool(levers) and not all(l.get("charging") for l in levers)


def launch_chairs(sts):
    return [s for s in sts if s.get("launch") and s.get("stand")]


def _walk_len(a, b):
    """Walking distance on the learned map (stairs count), or straight distance x2 if no route."""
    r = nav.path(a, b)
    if not r:
        return 2 * _dist(a, b) + 50
    pts = [a] + [w["pos"] for w in r]
    return sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def find_station(key, pos=None):
    """Station dict by its exact module (or chair) id, or None. LAUNCH: the
    nearest free ship-launch chair in the hub."""
    p, sts, _ = snapshot()
    if key == NEAREST:
        seated = p.get("seated") or ""
        free = [s for s in sts if s.get("stand") and station_key(s) and s.get("free", True)
                and station_key(s) != seated and s.get("kind") != "terminal"]
        if not free or pos is None:
            return free[0] if free else None
        return min(free, key=lambda s: _walk_len(pos, s["stand"]))
    if key == LAUNCH:
        free = [s for s in launch_chairs(sts) if s.get("free", True)]
        if not free:
            return None
        return min(free, key=lambda s: _dist(s["stand"], pos)) if pos else free[0]
    for s in sts:
        if s.get("stand") and station_key(s) == key:
            return s
    return None


def _station_type(st):
    text = (st.get("module_type", "") + " " + st.get("module", "") + " " + st.get("chair", "")).lower()
    for t, words in TARGET_TYPES.items():
        if any(w in text for w in words):
            return t
    return None


def station_labels(sts):
    """Readable Finnish name per station key: "tykki", or "vasen etu tykki" when there
    are several of a kind (ship axes: +x right, +y up, +z forward)."""
    groups = {}
    for s in sts:
        if s.get("stand") and station_key(s):
            groups.setdefault(_station_type(s), []).append(s)
    labels = {}
    for t, group in groups.items():
        for s in group:
            base = TARGET_LABELS.get(t) or station_key(s)
            if len(group) == 1:
                labels[station_key(s)] = base
                continue
            mean = [sum(g["pos"][i] for g in group) / len(group) for i in range(3)]
            words = []
            for i, low, high, gap in ((1, "ala", "ylä", 1.5), (2, "taka", "etu", 0.5), (0, "vasen", "oikea", 0.5)):
                d = s["pos"][i] - mean[i]
                if abs(d) > gap:
                    words.append(high if d > 0 else low)
            labels[station_key(s)] = " ".join(words + [base])
    # Still the same name twice: number them.
    same = {}
    for k, v in sorted(labels.items()):
        same.setdefault(v, []).append(k)
    for v, keys in same.items():
        if len(keys) > 1:
            for n, k in enumerate(keys, 1):
                labels[k] = f"{v} {n}"
    return labels


MOVE_ACTIONS = [
    ("Kävele vähän eteenpäin", {"kind": "move", "keys": ["w"], "secs": 1.0, "run": False, "desc": "eteenpäin"}),
    ("Kävele pitkästi eteenpäin", {"kind": "move", "keys": ["w"], "secs": 3.0, "run": False, "desc": "eteenpäin"}),
    ("Juokse eteenpäin", {"kind": "move", "keys": ["w"], "secs": 3.0, "run": True, "desc": "eteenpäin"}),
    ("Peruuta taaksepäin", {"kind": "move", "keys": ["s"], "secs": 1.0, "run": False, "desc": "taaksepäin"}),
    ("Astu vasemmalle", {"kind": "move", "keys": ["a"], "secs": 1.0, "run": False, "desc": "vasemmalle"}),
    ("Astu oikealle", {"kind": "move", "keys": ["d"], "secs": 1.0, "run": False, "desc": "oikealle"}),
    ("Käänny vasemmalle", {"kind": "turn", "degrees": -90, "desc": "vasemmalle"}),
    ("Käänny oikealle", {"kind": "turn", "degrees": 90, "desc": "oikealle"}),
    ("Käänny vähän vasemmalle", {"kind": "turn", "degrees": -30, "desc": "vähän vasemmalle"}),
    ("Käänny vähän oikealle", {"kind": "turn", "degrees": 30, "desc": "vähän oikealle"}),
    ("Käänny ympäri", {"kind": "turn", "degrees": 180, "desc": "ympäri"}),
    ("Hyppää", {"kind": "jump"}),
    ("Pysähdy / lopeta liikkuminen", {"kind": "stop"}),
]


def available_actions():
    """What Ismo's character can do right now, for the bot's decision model.

    Returns {"where": "...", "actions": [{"id", "label", "cmd"}]}; no actions when
    the game isn't running.
    """
    p, sts, sh = snapshot()
    if not fresh(p) or not p.get("pos"):
        return {"where": "", "actions": []}
    if nav.ship != sh:
        nav.reload(sh)
    hub = sh == "Hub"
    labels = station_labels(sts) if not hub else {}
    seated = p.get("seated") or ""
    if hub:
        where = "Ismon hahmo on pelin aulassa (hub), ei aluksella."
    else:
        where = f"Ismon hahmo on aluksella ({sh})."
        if seated:
            where += f" Hän istuu paikalla: {labels.get(seated, seated)}."
    acts = []
    launch = launch_chairs(sts) if hub else []
    on_launch = any(station_key(s) == seated for s in launch)
    if launch and not on_launch and any(s.get("free", True) for s in launch):
        acts.append(("Mene alukseen: istu johonkin vapaaseen tuoliin, josta pääsee alukseen",
                     {"kind": "goto", "station": LAUNCH}))
    if on_launch:
        where += " Hän istuu jo tuolissa, josta pääsee alukseen."
    if hub and p.get("terminal_open"):
        where += " Hänellä on henkilökohtainen varustepääte (loadout) auki."
    elif hub and terminals(sts):
        acts.append(("Mene koneelle: lähimmälle omalle varustekoneelle / päätteelle (loadout-kone, "
                     "jolla vaihdetaan varusteet ja ulkonäkö) ja avaa se", {"kind": "use_terminal"}))
    empty = [s for s in computer_sockets(sts) if not s.get("full")]
    unpowered = [s for s in computer_sockets(sts) if s.get("full") and not s.get("powered") and s.get("switch")]
    if not hub and ((empty and (p.get("carrying_homunculus") or homunculi(sts))) or unpowered
                    or drives_need_charging(sts) or exit_vector_needed(sts)):
        acts.append(("Laita alus kuntoon: hae homunculus, vie se keskustietokoneeseen (aluksen "
                     "tietokoneen pesään), käynnistä keskustietokone, lataa hyppymoottorit "
                     "(void drive) ja aseta pakosuunta tähtikartalta, jotta alus toimii", {"kind": "fix_ship"}))
    elif not hub and computer_sockets(sts) and not empty:
        where += " Aluksen keskustietokoneessa on jo homunculus, se on päällä ja hyppymoottorit latautuvat."
    # Offered whenever the ship has a launcher: if there's no missile or no room, he says so
    # (better than the request matching some other task).
    if not hub and launcher_sockets(sts):
        acts.append(("Lataa ohjus: hae lähin ohjus (valmistimesta, lattialta tai hyllyltä) ja vie se ohjuslaukaisimeen (tai "
                     "laukaisimen viereiselle hyllylle, jos laukaisin on jo ladattu)", {"kind": "load_missile"}))
    # Both offered always: if it's already that way he says so (better than a wrong match).
    if not hub and gravity_scoops(sts):
        acts.append(("Laita imu päälle: käynnistä gravity scoop (imuri, joka imee tavarat avaruudesta "
                     "alukseen) sen virtakytkimestä", {"kind": "gravity_scoop", "on": True}))
        acts.append(("Laita imu pois: sammuta gravity scoop (imuri) sen virtakytkimestä",
                     {"kind": "gravity_scoop", "on": False}))
    h = helm_info(sts)
    if not hub and h and h.get("jump_state", "") in JUMP_IDLE_STATES and find_station(h.get("module", "")):
        acts.append(("Lähde valonnopeuteen: istu pilotin paikalle ruoriin, käynnistä ruori, odota että "
                     "kaikki istuvat ja vedä hyppyvipua (tyhjiöhyppy / void jump)", {"kind": "lightspeed"}))
    if not seated and (labels or launch):
        acts.append(("Istu lähimpään vapaaseen tuoliin (\"istumaan\", \"istu alas\", \"mene istumaan\" "
                     "ilman tiettyä paikkaa)", {"kind": "goto", "station": NEAREST}))
    for key, label in sorted(labels.items(), key=lambda kv: kv[1]):
        if key != seated:
            acts.append((f"Mene istumaan: {label}", {"kind": "goto", "station": key}))
    for name, place in sorted(nav.places.items()):
        if place.get("pos"):
            acts.append((f"Mene paikkaan: {name}", {"kind": "goto_place", "name": name}))
    if seated:
        acts.append(("Nouse seisomaan", {"kind": "stand_up"}))
    acts += MOVE_ACTIONS
    acts.append(("Lopeta reitin nauhoitus", {"kind": "record_stop"}) if recorder.on
                else ("Aloita reitin nauhoitus (opetusdemo)", {"kind": "record_start"}))
    return {"where": where,
            "actions": [{"id": f"a{i}", "label": l, "cmd": c} for i, (l, c) in enumerate(acts, 1)]}

# --- Navigator -----------------------------------------------------------------


class Navigator:
    def __init__(self):
        self._cancel = threading.Event()
        self._thread = None
        self.status = "idle"
        self._blocked_link = False

    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def stop(self):
        self._cancel.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._release()

    def goto(self, key, run=None):
        p, _, sh = snapshot()
        if not fresh(p):
            return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
        if not gi.game_in_front():
            return f"ohitettu: '{gi.MOVE_WINDOW}' ei ole edessä"
        if nav.ship != sh:
            nav.reload(sh)
        if key == LAUNCH and any(station_key(s) == p.get("seated") for s in launch_chairs(snapshot()[1])):
            return "jo siellä"
        st = find_station(key, p["pos"])
        if st is None:
            return "ei vapaata tuolia" if key in (LAUNCH, NEAREST) else f"ei löydy asemaa '{key}'"
        if p.get("seated") and p["seated"] == station_key(st):
            return "jo siellä"
        self.stop()
        gi.stop()
        self._cancel.clear()
        run = NAV_RUN if run is None else run
        self._thread = threading.Thread(target=self._task, args=(self._run, st, run), daemon=True)
        self._thread.start()
        return f"menossa: {st.get('module') or st.get('chair')}"

    # -- internals --

    def _release(self):
        for k in ("w", "a", "s", "d", "shift"):
            gi.key_up(k)

    def _cancelled(self):
        return self._cancel.is_set() or not gi.game_in_front()

    def _run(self, st, run):
        try:
            self.status = "starting"
            _dbg_open()
            _dbg("goto", snapshot()[0], target=st.get("module"), stand=st.get("stand"))
            p, _, _ = snapshot()
            if p.get("seated"):
                self._stand_up()
            # After standing up: in a chair the mouse aims the turret/ship, not the view.
            if not calib.get("px_per_deg") or calib.get("version") != CALIB_VERSION:
                calibrate()
            # Walk to where the user stood when they sat down here (within reach of the
            # clicker); without a demonstration, to the chair's stand-up point.
            spot = nav.sit_spots.get(station_key(st))
            goal = spot["pos"] if spot else st["stand"]
            if not self._walk_to(goal, station_key(st), run):
                return
            self._release()
            if self._sit(st):
                self.status = "arrived"
                print(f"[AGENT] Seated at {station_key(st)}")
            else:
                self.status = "arrived (not seated)"
        except Exception as e:
            self.status = f"error: {e}"
            print(f"[AGENT] Navigation error: {e}")
        finally:
            self._release()

    def _walk_to(self, goal, label, run):
        """Plans and follows a route to goal, replanning around blocked links. Sets status on failure."""
        for attempt in range(4):           # replan after hitting a blocked link
            p, _, _ = snapshot()
            route = self._plan(p["pos"], goal)
            if route is None:
                self.status = "no route"
                print(f"[AGENT] No route to {label} from {[round(c, 1) for c in p['pos']]}: "
                      f"I haven't seen anyone walk here yet — walk from here to there once and I'll learn it")
                return False
            print(f"[AGENT] Route to {label}: {len(route)} waypoints")
            route.insert(0, {"pos": list(p["pos"]), "id": None, "jump": False})   # starts where we stand
            self._blocked_link = False
            if self._follow(route, run):
                return True
            if not self._blocked_link:
                self.status = "failed"
                return False
        self.status = "failed"
        return False

    def goto_place(self, name, run=None):
        """Walks to a saved place, then faces where the user faced when saving it."""
        p, _, sh = snapshot()
        if not fresh(p):
            return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
        if nav.ship != sh:
            nav.reload(sh)
        if name not in nav.places:
            return f"ei löydy paikkaa: {name}"
        if not gi.game_in_front():
            return f"ohitettu: '{gi.MOVE_WINDOW}' ei ole edessä"
        place = nav.places[name]
        if _hdist(p["pos"], place["pos"]) < FINAL_RADIUS * 2:
            return "jo siellä"
        self.stop()
        gi.stop()
        self._cancel.clear()
        run = NAV_RUN if run is None else run
        self._thread = threading.Thread(target=self._task, args=(self._run_place, name, place, run), daemon=True)
        self._thread.start()
        return f"menossa: {name}"

    def _run_place(self, name, place, run):
        try:
            self.status = "starting"
            _dbg_open()
            _dbg("goto_place", snapshot()[0], target=name, goal=place["pos"])
            if snapshot()[0].get("seated"):
                self._stand_up()
            if not calib.get("px_per_deg") or calib.get("version") != CALIB_VERSION:
                calibrate()
            if not self._walk_to(place["pos"], name, run):
                return
            self._release()
            self._approach(place["pos"])
            self._turn_to(lambda q: (_wrap(place["yaw"] - q["yaw"]), place.get("pitch", 0) - q.get("pitch", 0)),
                          tolerance=5.0)
            self.status = "arrived"
            print(f"[AGENT] At {name}")
        except Exception as e:
            self.status = f"error: {e}"
            print(f"[AGENT] Navigation error: {e}")
        finally:
            self._release()

    def wander(self):
        """Idle stroll: walks (no running) to a random known spot nearby on the same floor."""
        p, _, sh = snapshot()
        if not fresh(p) or not p.get("pos"):
            return "ei telemetriaa"
        if nav.ship != sh:
            nav.reload(sh)
        lo, hi = IDLE_WANDER_M
        cands = [i for i in nav.near(p["pos"], hi, 1.0) if _hdist(nav.nodes[i], p["pos"]) >= lo]
        random.shuffle(cands)
        goal = next((nav.nodes[i] for i in cands[:8] if nav.path(p["pos"], nav.nodes[i]) is not None), None)
        if goal is None:
            return "ei paikkaa minne kävellä"
        self.stop()
        gi.stop()
        self._cancel.clear()
        self._thread = threading.Thread(target=self._run_wander, args=(list(goal),), daemon=True)
        self._thread.start()
        return f"kävelee {_hdist(goal, p['pos']):.0f} m"

    def _run_wander(self, goal):
        try:
            self.status = "idle walk"
            if not calib.get("px_per_deg") or calib.get("version") != CALIB_VERSION:
                calibrate()
            if self._walk_to(goal, "idle walk", run=False):
                self.status = "idle"
        except Exception as e:
            self.status = f"error: {e}"
            print(f"[AGENT] Idle walk error: {e}")
        finally:
            self._release()

    def use_terminal(self, run=None):
        """Walks to the nearest personal loadout terminal and opens it."""
        p, sts, _ = snapshot()
        if not fresh(p):
            return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
        if p.get("terminal_open"):
            return "jo siellä"
        terms = terminals(sts)
        if not terms:
            return "ei löydy päätettä"
        if not gi.game_in_front():
            return f"ohitettu: '{gi.MOVE_WINDOW}' ei ole edessä"
        # Nearest one the learned map reaches; any nearest one if the map reaches none.
        term = min(terms, key=lambda t: (not self._terminal_mapped(t), _hdist(t["clicker"], p["pos"])))
        self.stop()
        gi.stop()
        self._cancel.clear()
        run = NAV_RUN if run is None else run
        self._thread = threading.Thread(target=self._task, args=(self._run_terminal, term, run), daemon=True)
        self._thread.start()
        return f"menossa: {term['chair']}"

    @staticmethod
    def _stand_near(point, pos, above_floor, reach):
        """Where to stand to reach something at `point`: a learned waypoint about `reach`
        away (the user has walked there), else that far toward us at the point's floor."""
        floor = [point[0], point[1] - above_floor, point[2]]
        ids = nav.near(floor, 2.2, 1.5)
        if ids:
            best = min(ids, key=lambda i: abs(_hdist(nav.nodes[i], point) - reach))
            return list(nav.nodes[best])
        d = _hdist(pos, point) or 1.0
        k = reach / d
        return [point[0] + (pos[0] - point[0]) * k, floor[1], point[2] + (pos[2] - point[2]) * k]

    def fix_ship(self, run=None):
        """"Alus kuntoon": carries a homunculus into the central computer's socket."""
        p, sts, _ = snapshot()
        if not fresh(p):
            return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
        comps = computer_sockets(sts)
        if not comps:
            return "ei löydy keskustietokonetta"
        if all(s.get("full") and s.get("powered") for s in comps) and not drives_need_charging(sts) \
                and not exit_vector_needed(sts):
            return "jo siellä"
        needs_homunculus = not any(s.get("full") for s in comps)
        if needs_homunculus and not p.get("carrying_homunculus") and not homunculi(sts):
            return "ei löydy homunculusta"
        if not gi.game_in_front():
            return f"ohitettu: '{gi.MOVE_WINDOW}' ei ole edessä"
        self.stop()
        gi.stop()
        self._cancel.clear()
        run = NAV_RUN if run is None else run
        self._thread = threading.Thread(target=self._task, args=(self._run_fix_ship, run), daemon=True)
        self._thread.start()
        return "menossa: homunculus keskustietokoneeseen"

    def load_missile(self, run=None):
        """"Lataa ohjuksia": a missile from the fabricator into a launcher (or the shelf by it)."""
        p, sts, sh = snapshot()
        if not fresh(p):
            return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
        if not carrying_missile(p) and not missile_source(sts, p["pos"]):
            return "ei ohjusta (ei valmistimessa, lattialla eikä hyllyllä)"
        if p.get("carrying") and not carrying_missile(p):
            return f"ei käsiä vapaana ({p['carrying']})"
        if missile_target(sts, p["pos"]) is None:
            return "ei tyhjää paikkaa ohjukselle"
        if not gi.game_in_front():
            return f"ohitettu: '{gi.MOVE_WINDOW}' ei ole edessä"
        if nav.ship != sh:
            nav.reload(sh)
        self.stop()
        gi.stop()
        self._cancel.clear()
        run = NAV_RUN if run is None else run
        self._thread = threading.Thread(target=self._task, args=(self._run_load_missile, run), daemon=True)
        self._thread.start()
        return "menossa: ohjus laukaisimeen"

    def _run_load_missile(self, run):
        try:
            self.status = "starting"
            _dbg_open()
            if snapshot()[0].get("seated"):
                self._stand_up()
            if not calib.get("px_per_deg") or calib.get("version") != CALIB_VERSION:
                calibrate()
            p, sts, _ = snapshot()
            src = None if carrying_missile(p) else missile_source(sts, p["pos"])
            if not carrying_missile(p):
                if src is None:
                    self.status = "failed: no missile found"
                    return
                where_from = {"fabricator_socket": "fabricator", "loose_missile": "floor"}.get(src["kind"], "shelf")
                print(f"[AGENT] Fetching the missile ({src.get('held')}) from the {where_from} ({src['chair']})")
                held = src.get("held", "")
                grab_hit = lambda q: q.get("hover_socket") == src["chair"] or (held and q.get("hover") == held)
                if not self._go_and_click(src, grab_hit, carrying_missile, True, where_from, run,
                                          levels=(0, 7, -7, 14, -14)):
                    self.status = "failed: couldn't pick up the missile"
                    print("[AGENT] Couldn't pick up the missile")
                    return
                print("[AGENT] Got the missile")
            here = (src or {}).get("pos") or snapshot()[0]["pos"]
            target = missile_target(snapshot()[1], here, from_shelf=(src or {}).get("kind") == "shelf_socket")
            if target is None:
                self.status = "failed: no empty launcher or shelf"
                print("[AGENT] No empty launcher slot or shelf for the missile")
                return
            where = "launcher" if target["kind"] == "launcher_socket" else "shelf"
            print(f"[AGENT] Taking the missile to the {where} ({target['chair']})")
            put_hit = lambda q: q.get("hover_socket") == target["chair"]
            if not self._go_and_click(target, put_hit, lambda q: not q.get("carrying"), True,
                                      f"missile {where}", run, levels=(0, 7, -7, 14, -14)):
                self.status = f"failed: couldn't put the missile in the {where}"
                print(f"[AGENT] Couldn't put the missile in the {where}")
                return
            print(f"[AGENT] Missile is in the {where}")
            self.status = "arrived" if where == "launcher" else "arrived (shelf)"
        except Exception as e:
            self.status = f"error: {e}"
            print(f"[AGENT] Missile loading error: {e}")
        finally:
            self._release()

    def gravity_scoop(self, on, run=None):
        """"Laita imu päälle / pois": flips each gravity scoop's power switch to `on`."""
        p, sts, sh = snapshot()
        if not fresh(p):
            return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
        scoops = gravity_scoops(sts)
        if not scoops:
            return "ei löydy imua (gravity scoop) tai modi vanha"
        todo = [s for s in scoops if bool(s.get("on")) != on]
        if not todo:
            return "jo siellä"
        if not any(s.get("switch") for s in todo):
            return "ei löydy imun kytkintä"
        if not gi.game_in_front():
            return f"ohitettu: '{gi.MOVE_WINDOW}' ei ole edessä"
        if nav.ship != sh:
            nav.reload(sh)
        self.stop()
        gi.stop()
        self._cancel.clear()
        run = NAV_RUN if run is None else run
        self._thread = threading.Thread(target=self._task, args=(self._run_gravity_scoop, on, run), daemon=True)
        self._thread.start()
        return "menossa: imu " + ("päälle" if on else "pois")

    def _run_gravity_scoop(self, on, run):
        try:
            self.status = "starting"
            _dbg_open()
            if snapshot()[0].get("seated"):
                self._stand_up()
            if not calib.get("px_per_deg") or calib.get("version") != CALIB_VERSION:
                calibrate()
            word = "on" if on else "off"
            for _ in range(4):           # every scoop on the ship (usually one)
                if self._cancelled():
                    break
                todo = [s for s in gravity_scoops(snapshot()[1]) if bool(s.get("on")) != on and s.get("switch")]
                if not todo:
                    break
                here = snapshot()[0]["pos"]
                sc = min(todo, key=lambda s: _dist(s["switch"], here))

                def done(_q, chair=sc["chair"]):
                    s = next((x for x in gravity_scoops(snapshot()[1]) if x["chair"] == chair), None)
                    return bool(s) and bool(s.get("on")) == on

                print(f"[AGENT] Turning the gravity scoop {word} ({sc['chair']})")
                if not self._flip_switch(sc["chair"], sc["switch"], done, "gravity scoop", run,
                                         switch_name=sc.get("switch_name", "")):
                    self.status = f"failed: couldn't turn the gravity scoop {word}"
                    print(f"[AGENT] Couldn't turn the gravity scoop {word}")
                    return
                print(f"[AGENT] Gravity scoop is {word}")
            self.status = "stopped" if self._cancelled() else "arrived"
        except Exception as e:
            self.status = f"error: {e}"
            print(f"[AGENT] Gravity scoop error: {e}")
        finally:
            self._release()

    def lightspeed(self, run=None):
        """"Valonnopeuteen": pilot seat, helm on, wait for the crew, pull the jump lever, get up."""
        p, sts, sh = snapshot()
        if not fresh(p):
            return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
        h = helm_info(sts)
        if h is None:
            return "ei löydy ruoria"
        if h.get("jump_state", "") not in JUMP_IDLE_STATES:
            return "jo siellä"          # already jumping
        st = find_station(h.get("module", ""))
        if st is None:
            return "ei löydy pilotin tuolia"
        if not gi.game_in_front():
            return f"ohitettu: '{gi.MOVE_WINDOW}' ei ole edessä"
        if nav.ship != sh:
            nav.reload(sh)
        self.stop()
        gi.stop()
        self._cancel.clear()
        run = NAV_RUN if run is None else run
        self._thread = threading.Thread(target=self._task, args=(self._run_lightspeed, st, run), daemon=True)
        self._thread.start()
        return "menossa: valonnopeuteen"

    def _seated_use(self, target, point, hit, done, label, hold_s=1.0):
        """From a chair (free look): aims at point until hit(p), holds interact until done().
        done() reads the object list, which comes every 5 s, so it waits for that too.
        Never presses with nothing under the crosshair: that would stand up."""
        key = calib.get("interact_key", "e")
        for attempt in range(3):
            if self._cancelled():
                return False
            if not self._find_clicker(target, point, hit=hit):
                print(f"[AGENT] {label} not under the crosshair")
                continue
            if not hit(snapshot()[0]):
                continue
            self._hold_until(key, lambda q: done(), hold_s)
            end = time.monotonic() + 6.0
            while time.monotonic() < end and not self._cancelled():
                if done():
                    return True
                time.sleep(0.2)
        return done()

    def _look_away_and_stand(self):
        """Looks up off the console (nothing under the crosshair), then gets up."""
        for _ in range(3):
            q = snapshot()[0]
            if not q.get("hover_type") and not q.get("hover"):
                break
            self._look(0, -45 - q.get("pitch", 0))
            time.sleep(0.3)
        self._stand_up()

    def _run_lightspeed(self, st, run):
        try:
            self.status = "starting"
            _dbg_open()
            helm_key = station_key(st)
            p = snapshot()[0]
            if p.get("seated") != helm_key:
                if p.get("seated"):
                    self._stand_up()
                if not calib.get("px_per_deg") or calib.get("version") != CALIB_VERSION:
                    calibrate()
                spot = nav.sit_spots.get(helm_key)
                if not self._walk_to(spot["pos"] if spot else st["stand"], helm_key, run):
                    return
                self._release()
                if not self._sit(st):
                    self.status = "failed: couldn't sit at the helm"
                    print("[AGENT] Couldn't sit at the helm")
                    return
                print("[AGENT] Seated at the helm")
                time.sleep(1.0)        # free look starts after sitting down
            h = helm_info(snapshot()[1])
            if h and not h.get("on"):
                # Exactly the helm's power switch: the cruise mode switch is right next to it.
                name = h.get("switch_name", "")
                switch_hit = (lambda q: q.get("hover", "") == name) if name else \
                    (lambda q: "switch" in q.get("hover_type", "").lower() and "cruise" not in q.get("hover", "").lower())
                helm_on = lambda: bool((helm_info(snapshot()[1]) or {}).get("on"))
                if not self._seated_use({"chair": "Helm:switch"}, h["switch"], switch_hit, helm_on,
                                        "helm power switch"):
                    self.status = "failed: couldn't turn the helm on"
                    print("[AGENT] Couldn't turn the helm on")
                    return
                print("[AGENT] Helm is on")
            self.status = "helm on"          # the bot says "nyt mennään" here
            # Wait for everyone in a chair or turret, a full charge and a destination.
            end, last = time.monotonic() + LIGHTSPEED_WAIT_S, None
            while True:
                if self._cancelled():
                    self.status = "stopped"
                    return
                why = lightspeed_blockers(snapshot()[1])
                if not why:
                    break
                if why != last:
                    print(f"[AGENT] Waiting at the helm: {', '.join(why)}")
                    last = why
                    self.status = "waiting: " + ", ".join(why)
                if time.monotonic() > end:
                    self.status = "failed: waited too long (" + ", ".join(why) + ")"
                    return
                time.sleep(0.5)
            self.status = "pulling"
            h = helm_info(snapshot()[1])
            lname = h.get("lever_name", "")
            lever_hit = (lambda q: q.get("hover", "") == lname) if lname else \
                (lambda q: "lever" in (q.get("hover_type", "") + " " + q.get("hover", "")).lower())
            jumping = lambda: (helm_info(snapshot()[1]) or {}).get("jump_state", "") not in JUMP_IDLE_STATES
            pulled, end = False, time.monotonic() + 90
            while h.get("lever") and not pulled and time.monotonic() < end and not self._cancelled():
                pulled = self._seated_use({"chair": "Helm:jump_lever"}, h["lever"], lever_hit,
                                          jumping, "jump lever", hold_s=JUMP_LEVER_HOLD_S)
                if not pulled:
                    print("[AGENT] Jump didn't start yet, pulling again soon")
                    time.sleep(3.0)
            if not pulled:
                self.status = "failed: couldn't pull the jump lever"
                print("[AGENT] Couldn't pull the jump lever")
                return
            print("[AGENT] Jump lever pulled, off to lightspeed")
            # Stay in the pilot seat while the jump gets going, then get up.
            end = time.monotonic() + JUMP_SEAT_S
            while time.monotonic() < end and not self._cancelled():
                time.sleep(0.2)
            if self._cancelled():
                self.status = "stopped"
                return
            self._look_away_and_stand()
            self.status = "arrived"
        except Exception as e:
            self.status = f"error: {e}"
            print(f"[AGENT] Lightspeed error: {e}")
        finally:
            self._release()

    def _go_and_click(self, target, hit, done, remember, label, run, aim_up=0.0, levels=(0, 7, -7, 14)):
        """Walks within reach of target, aims until hit(p), left-clicks until done(p).
        aim_up: aim this much above the reported point (its hit box sits higher)."""
        sid = socket_key(target)
        spot = socket_spots(nav.ship).get(sid) if sid else None
        above = 0.3 if target.get("kind") == "loose_missile" else 1.0     # lying on the floor
        goal = spot["pos"] if spot else self._stand_near(target["clicker"], snapshot()[0]["pos"], above,
                                                         HOMUNCULUS_REACH)
        if not self._walk_to(goal, label, run):
            return False
        self._release()
        self._approach(goal)
        if spot:
            # Where you stood and looked when you did this: look the same way and click.
            q = self._turn_to(lambda q: (_wrap(spot["yaw"] - q["yaw"]), spot["pitch"] - q.get("pitch", 0)),
                              tolerance=2.5)
            if hit(q) or hit(snapshot()[0]):
                gi.mouse_click()
                end = time.monotonic() + 2.0
                while time.monotonic() < end:
                    if done(snapshot()[0]):
                        print(f"[AGENT] {label}: used the learned spot")
                        return True
                    time.sleep(0.05)
            print(f"[AGENT] {label}: learned spot didn't hit, searching")
        for attempt in range(3):
            if self._cancelled():
                return False
            aim = [target["clicker"][0], target["clicker"][1] + aim_up, target["clicker"][2]]
            if not self._find_clicker(target, aim, hit=hit, remember=remember, levels=levels):
                print(f"[AGENT] {label} not under the crosshair, stepping closer")
                gi.key_down("w"); time.sleep(0.15); gi.key_up("w")
                time.sleep(0.25)
                continue
            gi.mouse_click()
            end = time.monotonic() + 2.0
            while time.monotonic() < end:
                if done(snapshot()[0]):
                    return True
                time.sleep(0.05)
        return False

    def _power_on_computer(self, run, inserted=None):
        """Flips the central computer's power switch (interact key) until it's on.
        inserted: the socket we just filled (the object list may still call it empty)."""
        socks = computer_sockets(snapshot()[1])
        comp = next((s for s in socks if s["chair"] == inserted), None) if inserted else None
        comp = comp or next((s for s in socks if s.get("full")), None)
        if comp is None:
            print("[AGENT] Central computer still reported empty")
            return False
        if comp.get("powered"):
            return True

        def powered(_q):
            c = next((s for s in computer_sockets(snapshot()[1]) if s["chair"] == comp["chair"]), None)
            return bool(c and c.get("powered"))

        return self._flip_switch(comp["chair"], comp.get("switch"), powered, "central computer", run)

    def _flip_switch(self, key_name, switch_pos, is_on, label, run, switch_name=""):
        """Walks to a module's power switch and presses interact on it until is_on().
        switch_name: exactly that switch under the crosshair (others may sit next to it)."""
        if not switch_pos:
            print(f"[AGENT] {label}: power switch not reported")
            return False
        target = {"chair": key_name + ":switch", "clicker": switch_pos}
        if switch_name:
            switch_hit = lambda q: q.get("hover", "") == switch_name
        else:
            switch_hit = lambda q: any(w in (q.get("hover_type", "") + " " + q.get("hover", "")).lower()
                                       for w in ("switch", "clicker"))
        goal = self._stand_near(switch_pos, snapshot()[0]["pos"], 1.0, HOMUNCULUS_REACH)
        if not self._walk_to(goal, f"{label} power switch", run):
            return False
        self._release()
        self._approach(goal)
        key = calib.get("interact_key", "e")
        for attempt in range(3):
            if self._cancelled():
                return False
            if not self._find_clicker(target, switch_pos, hit=switch_hit):
                gi.key_down("w"); time.sleep(0.15); gi.key_up("w")
                time.sleep(0.25)
                continue
            self._hold_until(key, is_on, 1.0)
            # The object list (with the on/off state) comes every 5 s: wait for it.
            end = time.monotonic() + 6.0
            while time.monotonic() < end:
                if is_on(None):
                    return True
                time.sleep(0.2)
        return False

    def _set_exit_vector(self, run):
        """Walks to the astral map, opens it, presses "set escape vector", closes it again."""
        global _mod_action
        sts = snapshot()[1]
        m = astral_map(sts)
        if m is None:
            print("[AGENT] No astral map reported, skipping the escape vector")
            return True
        if not exit_vector_needed(sts):
            print(f"[AGENT] Escape vector: nothing to do (map: {m.get('map_state') or '?'})")
            return True
        name = m.get("clicker_name", "")
        hit = (lambda q: q.get("hover", "") == name) if name else None
        spot = socket_spots(nav.ship).get("AstralMap")
        if spot:
            goal = spot["pos"]
        else:
            # The map's click point floats over the table: stand on the walkable spot nearest to it.
            c = m["clicker"]
            cands = [n for n in nav.nodes if _hdist(n, c) > 0.5 and _dist(n, c) < 4.0]
            if not cands:
                print("[AGENT] No walkable spot near the astral map")
                return False
            goal = list(min(cands, key=lambda n: _dist(n, c)))
        if not self._walk_to(goal, "astral map", run):
            return False
        self._release()
        self._approach(goal)
        if spot:
            self._turn_to(lambda q: (_wrap(spot["yaw"] - q["yaw"]), spot["pitch"] - q.get("pitch", 0)),
                          tolerance=2.5)
        key = calib.get("interact_key", "e")
        opened = False
        for attempt in range(3):
            if self._cancelled():
                return False
            if not (hit and hit(snapshot()[0])) and not self._find_clicker(m, m["clicker"], hit=hit):
                print("[AGENT] Astral map not under the crosshair, stepping closer")
                gi.key_down("w"); time.sleep(0.15); gi.key_up("w")
                time.sleep(0.25)
                continue
            if self._hold_until(key, lambda q: bool(q.get("terminal_open")), 1.5):
                opened = True
                break
        if not opened:
            print("[AGENT] Couldn't open the astral map")
            return False
        print("[AGENT] Astral map open")
        time.sleep(1.0)                          # let the map UI settle
        done = lambda: not exit_vector_needed(snapshot()[1]) or \
            (helm_info(snapshot()[1]) or {}).get("jump_state") == "VoidJumpExitVectorSet"
        ok = False
        for attempt in range(2):
            _mod_action = "set_exit_vector"     # the mod presses the map's button
            end = time.monotonic() + 7.0         # object list comes every 5 s
            while time.monotonic() < end and not self._cancelled():
                if done():
                    ok = True
                    break
                time.sleep(0.2)
            if ok or self._cancelled():
                break
        print("[AGENT] Escape vector set" if ok else "[AGENT] Escape vector didn't get set")
        # Close the map: the interact key leaves a terminal.
        gi.key_down(key); time.sleep(0.1); gi.key_up(key)
        end = time.monotonic() + 2.0
        while time.monotonic() < end and snapshot()[0].get("terminal_open"):
            time.sleep(0.1)
        return ok

    def _charge_void_drives(self, run):
        """Turns the void drive on if needed, then pulls each engine's charge lever that
        isn't charging yet. A lever that is already locked in is never touched: pulling
        it again would unlock it and stop that engine charging."""
        sts = snapshot()[1]
        vd = void_drive(sts)
        if vd is None:
            print("[AGENT] No void drive reported, skipping charging")
            return True
        if not drives_need_charging(sts):
            return True
        def on(_q):
            v = void_drive(snapshot()[1])
            return bool(v and v.get("on"))
        if not vd.get("on") and not vd.get("switch"):
            # No switch of its own: it comes on with the computer; the object list may lag.
            end = time.monotonic() + 6.0
            while time.monotonic() < end and not on(None) and not self._cancelled():
                time.sleep(0.2)
            vd = void_drive(snapshot()[1]) or vd
        if not vd.get("on"):
            if not self._flip_switch(vd["chair"], vd.get("switch"), on, "void drive", run):
                return False
            print("[AGENT] Void drive is on")
        key = calib.get("interact_key", "e")
        done = set()
        for _ in range(4):
            if self._cancelled():
                return False
            levers = [l for l in void_levers(snapshot()[1])
                      if not l.get("charging") and l["chair"] not in done]
            if not levers:
                return True
            here = snapshot()[0]["pos"]
            lever = min(levers, key=lambda l: _dist(l["pos"], here))

            def charging(_q, chair=lever["chair"]):
                l = next((x for x in void_levers(snapshot()[1]) if x["chair"] == chair), None)
                return bool(l and l.get("charging"))

            lever_hit = lambda q: "lever" in (q.get("hover_type", "") + " " + q.get("hover", "")).lower()
            goal = self._stand_near(lever["pos"], here, 1.0, HOMUNCULUS_REACH)
            if not self._walk_to(goal, "void drive lever", run):
                return False
            self._release()
            self._approach(goal)
            pulled = False
            for attempt in range(3):
                if self._cancelled():
                    return False
                if not self._find_clicker(lever, lever["pos"], hit=lever_hit):
                    gi.key_down("w"); time.sleep(0.15); gi.key_up("w")
                    time.sleep(0.25)
                    continue
                # Hold until the engine reports charging (state comes every 5 s);
                # holding longer than the pull is harmless, only a new press unlocks.
                self._hold_until(key, charging, 7.0)
                end = time.monotonic() + 6.0
                while time.monotonic() < end and not charging(None):
                    time.sleep(0.2)
                if charging(None):
                    pulled = True
                    break
            if not pulled:
                print("[AGENT] Couldn't pull a void drive lever")
                return False
            done.add(lever["chair"])
            print(f"[AGENT] Void drive engine {lever.get('index', '?')} charging")
        return not drives_need_charging(snapshot()[1])

    def _run_fix_ship(self, run):
        try:
            self.status = "starting"
            _dbg_open()
            if snapshot()[0].get("seated"):
                self._stand_up()
            if not calib.get("px_per_deg") or calib.get("version") != CALIB_VERSION:
                calibrate()
            p, sts, _ = snapshot()
            if any(s.get("full") for s in computer_sockets(sts)):
                pass                               # homunculus already in: just power it on
            elif not p.get("carrying_homunculus"):
                if p.get("carrying"):
                    print(f"[AGENT] Hands full ({p['carrying']}): can't pick up the homunculus")
                    self.status = "failed: hands full"
                    return
                hom = min(homunculi(sts), key=lambda h: _dist(h["pos"], p["pos"]))
                print(f"[AGENT] Fetching the homunculus ({hom.get('name')})")
                grabbable = lambda q: any(w in (q.get("hover_type", "") + " " + q.get("hover", "")).lower()
                                          for w in ("grabbable", "socket", "homunc", "carryable"))
                if not self._go_and_click(hom, grabbable, lambda q: bool(q.get("carrying_homunculus")),
                                          False, "homunculus", run):
                    self.status = "failed: couldn't pick up the homunculus"
                    print("[AGENT] Couldn't pick up the homunculus")
                    return
                print("[AGENT] Got the homunculus")
            sockets = [s for s in computer_sockets(snapshot()[1]) if not s.get("full")]
            if sockets:
                sock = min(sockets, key=lambda s: _dist(s["pos"], snapshot()[0]["pos"]))
                # Only the homunculus socket (the computer has others, lower down).
                socket_hit = lambda q: bool(q.get("hover_homunculus_socket"))
                if not self._go_and_click(sock, socket_hit, lambda q: not q.get("carrying"), True,
                                          "central computer", run, levels=(0, -7, 7, -14, 14)):
                    self.status = "failed: couldn't insert the homunculus"
                    print("[AGENT] Couldn't put the homunculus in the central computer")
                    return
                print("[AGENT] Homunculus is in the central computer")
                # Straight to the switch: we just saw it go in (no waiting for the 5 s object list).
                inserted = sock["chair"]
            else:
                inserted = None
            if not self._power_on_computer(run, inserted):
                self.status = "failed: couldn't turn the central computer on"
                print("[AGENT] Couldn't turn the central computer on")
                return
            print("[AGENT] Central computer is on")
            if not self._charge_void_drives(run):
                self.status = "failed: couldn't charge the void drives"
                print("[AGENT] Couldn't charge the void drives")
                return
            print("[AGENT] Void drives charging")
            if self._set_exit_vector(run):
                self.status = "arrived"
            else:
                self.status = "failed: couldn't set the escape vector"
                print("[AGENT] Couldn't set the escape vector")
        except Exception as e:
            self.status = f"error: {e}"
            print(f"[AGENT] Navigation error: {e}")
        finally:
            self._release()

    @staticmethod
    def _terminal_floor(term):
        c = term["clicker"]
        return [c[0], c[1] - EYE_HEIGHT + 0.3, c[2]]          # screens sit around chest height

    @classmethod
    def _terminal_mapped(cls, term):
        return bool(nav.near(cls._terminal_floor(term), 2.2, 1.5))

    @classmethod
    def _terminal_stand(cls, term, pos):
        """Where to stand to use a terminal: a learned waypoint about an arm's length
        in front of the screen (the user has walked there), else that far toward us."""
        c = term["clicker"]
        floor = cls._terminal_floor(term)
        ids = nav.near(floor, 2.2, 1.5)
        if ids:
            best = min(ids, key=lambda i: abs(_hdist(nav.nodes[i], c) - TERMINAL_REACH))
            return list(nav.nodes[best])
        d = _hdist(pos, c) or 1.0
        k = TERMINAL_REACH / d
        return [c[0] + (pos[0] - c[0]) * k, floor[1], c[2] + (pos[2] - c[2]) * k]

    def _run_terminal(self, term, run):
        try:
            self.status = "starting"
            _dbg_open()
            _dbg("terminal", snapshot()[0], target=term["chair"], clicker=term["clicker"])
            if snapshot()[0].get("seated"):
                self._stand_up()
            if not calib.get("px_per_deg") or calib.get("version") != CALIB_VERSION:
                calibrate()
            goal = self._terminal_stand(term, snapshot()[0]["pos"])
            if not self._walk_to(goal, term["chair"], run):
                return
            self._release()
            self._approach(goal)
            key = calib.get("interact_key", "e")
            for attempt in range(3):
                if self._cancelled():
                    return
                if not self._find_clicker(term, term["clicker"]):
                    print("[AGENT] Terminal screen not in sight, stepping closer")
                    gi.key_down("w"); time.sleep(0.15); gi.key_up("w")
                    time.sleep(0.25)
                    continue
                if self._hold_until(key, lambda q: bool(q.get("terminal_open")), 1.5):
                    self.status = "arrived"
                    print(f"[AGENT] Terminal open: {term['chair']}")
                    return
            self.status = "arrived (terminal not opened)"
        except Exception as e:
            self.status = f"error: {e}"
            print(f"[AGENT] Navigation error: {e}")
        finally:
            self._release()

    def _plan(self, pos, goal):
        """Route from pos to goal over the map, or None.

        If we're a bit off the map (no waypoint within 2.5 m), walk straight to one of
        the nearest waypoints on the same floor (up to 8 m) that does lead to the goal.
        """
        route = nav.path(pos, goal)
        if route is not None:
            return route
        if _dist(pos, goal) < 4.0:
            return [{"pos": goal, "id": None, "jump": False}]       # close enough to go straight
        for i in nav.near(pos, 8.0, 1.2)[:6]:
            rest = nav.path(nav.nodes[i], goal)
            if rest is not None:
                print(f"[AGENT] Off the map here, heading to the nearest known spot "
                      f"({_hdist(pos, nav.nodes[i]):.1f} m) first")
                return rest
        return None

    def _look(self, yaw_err, pitch_err=0.0, max_deg=90.0):
        """One mouse move that should turn the view by the given degrees (capped)."""
        ppd = calib["px_per_deg"]
        yaw_err = max(-max_deg, min(max_deg, yaw_err))
        pitch_err = max(-max_deg / 2, min(max_deg / 2, pitch_err))
        gi.mouse_move(round(yaw_err * ppd), round(pitch_err * abs(ppd)))

    def _settled_sample(self, timeout=0.8):
        """Waits until the view stops moving (the game smooths mouse look over several frames)."""
        last = _wait_new_sample(time.monotonic(), 0.5)    # strictly after the mouse move
        end = time.monotonic() + timeout
        while time.monotonic() < end and not self._cancelled():
            p = _next(last)
            if abs(_wrap(p.get("yaw", 0) - last.get("yaw", 0))) < 1.0 and abs(p.get("pitch", 0) - last.get("pitch", 0)) < 1.0:
                return p
            last = p
        return last

    def _turn_to(self, target_fn, tolerance=8.0, tries=6):
        """Turns in place until target_fn(p) -> (yaw_err, pitch_err) is within tolerance.

        Move, wait for the view to settle, measure, correct: no overshoot even
        with mouse smoothing or telemetry lag.
        """
        p = self._settled_sample(0.3)
        for _ in range(tries):
            if self._cancelled():
                return p
            ey, ep = target_fn(p)
            _dbg("turn", p, err=ey, perr=ep)
            if abs(ey) < tolerance and abs(ep) < tolerance:
                return p
            self._look(ey, ep)
            p = self._settled_sample()
        return p

    def _check_heading(self, p, walking):
        """While walking straight ahead (only W held): compares the way we really move with
        the reported yaw. If they keep disagreeing (after void travel the mod's yaw was
        seen ~200° off), stores the difference in _yaw_offset. True if it just changed."""
        global _yaw_offset
        prev = getattr(self, "_heading_prev", None)
        self._heading_prev = p if walking else None
        diffs = self.__dict__.setdefault("_heading_diffs", [])
        if not walking or prev is None or p.get("yaw_raw") is None or prev.get("yaw_raw") is None:
            return False
        dx, dz = p["pos"][0] - prev["pos"][0], p["pos"][2] - prev["pos"][2]
        moved = math.hypot(dx, dz)
        if moved < HEADING_MIN_MOVE or abs(_wrap(p["yaw_raw"] - prev["yaw_raw"])) > 5:
            return False
        # Full speed only: sliding along a wall also moves "sideways", but slower.
        dt = (p.get("t") or 0) - (prev.get("t") or 0)
        if dt <= 0 or moved / dt < HEADING_MIN_SPEED:
            return False
        diffs.append(_wrap(math.degrees(math.atan2(dx, dz)) - p["yaw_raw"]))
        del diffs[:-HEADING_SAMPLES]
        if len(diffs) < HEADING_SAMPLES:
            return False
        # Median around the circle: relative to the first sample, so ±180 wraps cleanly.
        rel = sorted(_wrap(d - diffs[0]) for d in diffs)
        if rel[-1] - rel[0] > HEADING_SPREAD:
            return False             # not consistent (bumped, sliding): keep measuring
        offset = _wrap(diffs[0] + rel[len(rel) // 2])
        if abs(_wrap(offset - _yaw_offset)) < HEADING_FIX_DEG:
            return False
        print(f"[AGENT] Heading is off by {_wrap(offset - _yaw_offset):.0f}° (void travel?), correcting")
        _yaw_offset = offset
        diffs.clear()
        self._heading_prev = None
        _dbg("heading_fix", p, yaw_offset=offset)
        return True

    def _follow(self, route, run):
        """Walks the route without stopping at waypoints ("pure pursuit").

        Every telemetry tick: find where we are along the route, steer toward a
        point LOOKAHEAD metres further on, keep W held. Only a big heading error
        (bumped, overshot a corner) stops to turn in place. The last metres go
        in short pulses so we don't overshoot the post.
        """
        pts = [w["pos"] for w in route]
        seg_len = [_hdist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        total = sum(seg_len)
        jumps = {i for i in range(1, len(route)) if route[i].get("jump")}
        corners = route_corners(pts, seg_len)
        jumped = set()
        idx = 0                      # current segment
        walking = False
        best_prog, best_idx, best_at, unstick = -1.0, 0, time.monotonic(), 0

        def locate(pos):
            """(segment, progress in metres along the route) of the closest point, searching ahead only.

            In 3D: a lift / tall stairs is a stack of waypoints straight up (no horizontal
            length), and a floor can lie above the route below it. So distance counts
            height too, and segments with no horizontal length don't use up the
            look-ahead window (else the first segment after a lift is never reached).
            """
            nonlocal idx
            best = None
            i, counted = idx, 0
            while i < len(seg_len) and counted < 4:
                a, b = pts[i], pts[i + 1]
                d3 = [b[k] - a[k] for k in range(3)]
                L3 = sum(c * c for c in d3) or 1e-9
                t = max(0.0, min(1.0, sum((pos[k] - a[k]) * d3[k] for k in range(3)) / L3))
                dd = math.sqrt(sum((pos[k] - (a[k] + t * d3[k])) ** 2 for k in range(3)))
                if best is None or dd < best[0] - 0.05:
                    best = (dd, i, sum(seg_len[:i]) + t * seg_len[i])
                if seg_len[i] > 0.2:
                    counted += 1
                i += 1
            idx = best[1]
            return best[2]

        def point_at(s):
            """Route point s metres from the start."""
            for i, L in enumerate(seg_len):
                if s <= L or i == len(seg_len) - 1:
                    t = 0 if L == 0 else min(1.0, s / L)
                    a, b = pts[i], pts[i + 1]
                    return [a[0] + t * (b[0] - a[0]), a[1], a[2] + t * (b[2] - a[2])]
                s -= L
            return pts[-1]

        def aim_err(p, target):
            want = math.degrees(math.atan2(target[0] - p["pos"][0], target[2] - p["pos"][2]))
            return _wrap(want - p["yaw"])

        goal = pts[-1]
        p = snapshot()[0]
        self._heading_prev = None
        while not self._cancelled():
            p = _next(p)
            if not fresh(p):
                print("[AGENT] Lost telemetry")
                return False
            d_goal = _hdist(p["pos"], goal)
            if d_goal < FINAL_RADIUS:
                return True
            prog = locate(p["pos"])
            remaining = total - prog
            if d_goal < APPROACH_DIST and remaining < APPROACH_DIST + 0.5:
                self._release()
                return self._approach(goal)
            near_corner = any(0 < c - prog < CORNER_SLOW for c in corners)
            fast = run and remaining > 4 and not near_corner
            look = point_at(corner_limited(min(total, prog + (LOOKAHEAD_RUN if fast else LOOKAHEAD)), prog, corners))
            # Never aim through (or near) an avoid zone: bend the aim point off it.
            look = _avoid_steer(nav.ship, p["pos"], look)
            err = aim_err(p, look)
            _dbg("follow", p, seg=idx, prog=prog, rem=remaining, err=err, walking=walking,
                 yaw_raw=p.get("yaw_raw"), yaw_offset=_yaw_offset)

            if self._check_heading(p, walking):
                walking = False          # yaw corrected: stop and re-aim with it

            if abs(err) > 70 or not walking:
                # Facing the wrong way (start, sharp corner, got bumped): stop and turn in place.
                self._release(); walking = False
                self._turn_to(lambda q: (aim_err(q, look), -q.get("pitch", 0)), tolerance=15)
                gi.key_down("w")
                if run and remaining > 4:
                    gi.key_down("shift")
                walking = True
                best_prog, best_at = prog, time.monotonic()
                continue

            # Steer smoothly; a fraction of the error per tick avoids zig-zag from lag.
            self._look(err * 0.4, -p.get("pitch", 0) * 0.3, max_deg=20)
            if run and (remaining < 4 or near_corner):
                gi.key_up("shift")
            elif fast:
                gi.key_down("shift")
            for j in jumps - jumped:
                if sum(seg_len[:j - 1]) - 0.5 < prog < sum(seg_len[:j]):
                    jumped.add(j)
                    gi.key_down("space"); time.sleep(0.08); gi.key_up("space")

            if prog > best_prog + 0.2 or idx > best_idx:     # riding a lift up is progress too
                best_prog, best_idx, best_at = prog, idx, time.monotonic()
            elif time.monotonic() - best_at > STUCK_S:
                unstick += 1
                if unstick > 3:
                    # Probably a link through a wall: remember it as blocked so the
                    # next plan goes around (the caller replans from here).
                    a, b = route[idx].get("id"), route[min(idx + 1, len(route) - 1)].get("id")
                    # Only if we're really on that link (not on the deck below it after a fall).
                    # Only if we're really on that link: at its height (not on the deck below
                    # after a fall) and right by it (not stuck somewhere off the route).
                    on_it = a is not None and b is not None and                         min(abs(nav.nodes[a][1] - p["pos"][1]), abs(nav.nodes[b][1] - p["pos"][1])) < 1.0 and                         _seg_dist(p["pos"], nav.nodes[a], nav.nodes[b]) < 1.0
                    if a is not None and b is not None and a != b and on_it:
                        nav.block(a, b)
                        self._blocked_link = True
                        print("[AGENT] Stuck, marking this link blocked and replanning")
                    elif a is not None and b is not None:
                        self._blocked_link = True     # fell off the route: plan again from here
                        print("[AGENT] Off the route (fell?), replanning from here")
                    else:
                        print("[AGENT] Stuck, giving up")
                    _dbg("stuck_giveup", p, prog=prog, link=[a, b])
                    return False
                print("[AGENT] Stuck, trying to get loose")
                _dbg("stuck", p, prog=prog)
                self._release(); walking = False
                side = "a" if unstick % 2 else "d"
                gi.key_down("space"); gi.key_down(side); gi.key_down("s")
                time.sleep(0.35)
                gi.key_up("space"); gi.key_up(side); gi.key_up("s")
                best_at = time.monotonic()
        return False

    def _approach(self, goal, tries=8):
        """Last metres: face the spot, short W pulses sized to the distance, re-measure."""
        p = snapshot()[0]
        for _ in range(tries):
            if self._cancelled():
                return False
            p = self._turn_to(lambda q: (_wrap(math.degrees(math.atan2(goal[0] - q["pos"][0], goal[2] - q["pos"][2])) - q["yaw"]),
                                         -q.get("pitch", 0)), tolerance=10)
            d = _hdist(p["pos"], goal)
            _dbg("approach", p, d=d)
            if d < FINAL_RADIUS:
                return True
            gi.key_down("w")
            time.sleep(max(0.06, min(0.4, d / WALK_SPEED * 0.8)))
            gi.key_up("w")
            time.sleep(0.25)    # let the character stop before measuring
            p = _next(p)
        return _hdist(p["pos"], goal) < FINAL_RADIUS * 2   # close enough to reach the chair

    def _aim_at(self, point):
        def aim(p):
            eye = [p["pos"][0], p["pos"][1] + EYE_HEIGHT, p["pos"][2]]
            want_yaw = math.degrees(math.atan2(point[0] - eye[0], point[2] - eye[2]))
            # Unity pitch: positive looks down.
            want_pitch = -math.degrees(math.atan2(point[1] - eye[1], _hdist(point, eye)))
            return _wrap(want_yaw - p["yaw"]), want_pitch - p.get("pitch", 0)
        self._turn_to(aim, tolerance=3.0, tries=8)

    @staticmethod
    def _on_clicker(p):
        """True if the crosshair is on a chair's clicker (what F would use)."""
        h = (p.get("hover", "") + " " + p.get("hover_type", "")).lower()
        return "clicker" in h

    def _find_clicker(self, st, aim, hit=None, remember=True, levels=(0, 7, -7, 14)):
        """Aims at the chair's clicker, then searches until the crosshair is on it.

        The clicker's reported position isn't exactly where its hit box is, so the
        computed aim can be off. The mod reports what the crosshair hovers, so:
        pan smoothly right and left (a few pitch levels), stop when the crosshair
        hits the clicker, back up a little if we overshot. The direction that
        worked is remembered per post, so next time it aims right there.
        """
        self._hit = hit or self._on_clicker
        self._remember = remember
        learned = calib.get("clicker_aim", {}).get(st.get("module") or st.get("chair")) if remember else None
        spot = nav.sit_spots.get(station_key(st))
        if learned:
            self._aim_at(learned)
        elif spot and _hdist(snapshot()[0]["pos"], spot["pos"]) < 0.6:
            # Standing where the user stood: look where they looked.
            self._turn_to(lambda q: (_wrap(spot["yaw"] - q["yaw"]), spot["pitch"] - q.get("pitch", 0)),
                          tolerance=2.0, tries=6)
        else:
            self._aim_at(aim)
        p = _next(_next(snapshot()[0]))          # hover updates with the next samples
        if self._hit(p):
            self._remember_aim(st, p, aim)
            return True
        base_yaw, base_pitch = p["yaw"], p.get("pitch", 0)
        step = 2.5                                # degrees per telemetry tick while panning
        for dp in levels:
            # Level dp: go to the right edge, then pan across to the left edge.
            self._turn_to(lambda q: (_wrap(base_yaw + 10 - q["yaw"]), base_pitch + dp - q.get("pitch", 0)),
                          tolerance=3.0, tries=3)
            for direction, span in ((1, 40), (-1, 80)):
                moved = 0.0
                while moved < span and not self._cancelled():
                    self._look(direction * step, 0, max_deg=step)
                    moved += step
                    p = _next(p)
                    if self._hit(p):
                        _dbg("search_hit", p, level=dp)
                        if self._confirm_clicker(direction, step):
                            self._remember_aim(st, snapshot()[0], aim)
                            return True
                if self._cancelled():
                    return False
        return False

    def _confirm_clicker(self, direction, step):
        """After a hit while panning: settle; if we slid past it, step back slowly until it's under the crosshair."""
        p = self._settled_sample(0.5)
        for _ in range(8):
            if self._hit(p):
                return True
            self._look(-direction * step / 2, 0)
            p = self._settled_sample(0.4)
        return self._hit(p)

    def _remember_aim(self, st, p, aim):
        """Stores the look point that hit the clicker (same distance as the reported clicker)."""
        if not getattr(self, "_remember", True):
            return
        eye = [p["pos"][0], p["pos"][1] + EYE_HEIGHT, p["pos"][2]]
        dist = _dist(eye, aim)
        yaw, pitch = math.radians(p["yaw"]), math.radians(p.get("pitch", 0))
        point = [eye[0] + dist * math.cos(pitch) * math.sin(yaw),
                 eye[1] - dist * math.sin(pitch),
                 eye[2] + dist * math.cos(pitch) * math.cos(yaw)]
        calib.setdefault("clicker_aim", {})[st.get("module") or st.get("chair")] = [round(c, 3) for c in point]
        _save_calib()

    def _sit(self, st):
        key = calib.get("interact_key", "e")
        aim = st.get("clicker") or st.get("pos")
        for attempt in range(3):
            if self._cancelled():
                return False
            found = self._find_clicker(st, aim) if aim else False
            if not found:
                # Maybe too far / at a bad angle: step toward the chair and search again.
                print("[AGENT] Clicker not in sight, stepping closer")
                self._turn_to(lambda q: (_wrap(math.degrees(math.atan2(aim[0] - q["pos"][0], aim[2] - q["pos"][2])) - q["yaw"]), 0),
                              tolerance=10)
                gi.key_down("w"); time.sleep(0.15); gi.key_up("w")
                time.sleep(0.25)
                continue
            if self._hold_until(key, lambda p: bool(p.get("seated")), SIT_TIMEOUT_S / 2):
                return True
        return False

    def _hold_until(self, key, done, timeout):
        """Holds `key` until done(player) is true (or timeout), then a little longer, like a person.

        The chair clickers are hold-to-use: a short tap does nothing.
        """
        gi.key_down(key)
        try:
            end = time.monotonic() + timeout
            while time.monotonic() < end and not self._cancelled():
                if done(snapshot()[0]):
                    time.sleep(0.15)
                    return True
                time.sleep(0.03)
            return False
        finally:
            gi.key_up(key)

    def _leave_terminal(self):
        """Closes whatever in-game screen is open (a terminal, the replicator, the astral
        map...: the mod reports them all as terminal_open). The interact key leaves one."""
        if not snapshot()[0].get("terminal_open"):
            return True
        key = calib.get("interact_key", "e")
        for _ in range(2):
            gi.key_down(key); time.sleep(0.1); gi.key_up(key)
            end = time.monotonic() + 2.0
            while time.monotonic() < end:
                if not snapshot()[0].get("terminal_open"):
                    print("[AGENT] Left the terminal for the new task")
                    time.sleep(0.3)
                    return True
                time.sleep(0.1)
        print("[AGENT] Couldn't leave the terminal")
        return False

    def _free(self, stand=True):
        """Gets out of a terminal and (stand=True) a chair, so a new task can start."""
        self._leave_terminal()
        if stand and snapshot()[0].get("seated"):
            self._stand_up()

    def _task(self, fn, *args):
        """Thread body of every task: out of any open screen first, then the task.
        (Chairs are left by each task itself: some, like the jump, use the one he's in.)"""
        try:
            self._leave_terminal()
        except Exception as e:
            print(f"[AGENT] Leaving the terminal failed: {e}")
        if not self._cancelled():
            fn(*args)

    def _stand_up(self):
        key = calib.get("interact_key", "e")
        for _ in range(2):
            if self._hold_until(key, lambda p: not p.get("seated"), 2.0):
                time.sleep(0.3)     # let the stand-up animation finish before walking
                return True
            time.sleep(0.3)
        raise RuntimeError("ei päässyt nousemaan tuolista")


navigator = Navigator()

# --- Commands --------------------------------------------------------------------


_last_command_at = 0.0      # monotonic; any command pauses idle life
_idle_paused_until = 0.0    # "seis": stand still for a while


def handle_command(cmd):
    """Runs one command dict (from available_actions). Returns a short status text."""
    global _last_command_at, _idle_paused_until
    kind = cmd.get("kind")
    _last_command_at = time.monotonic()
    if kind == "stop":
        _idle_paused_until = _last_command_at + IDLE_AFTER_STOP_S
    if kind == "goto":
        return navigator.goto(cmd["station"], cmd.get("run") or NAV_RUN)
    if kind == "goto_place":
        return navigator.goto_place(cmd["name"], cmd.get("run") or NAV_RUN)
    if kind == "fix_ship":
        return navigator.fix_ship(cmd.get("run") or NAV_RUN)
    if kind == "load_missile":
        return navigator.load_missile(cmd.get("run") or NAV_RUN)
    if kind == "lightspeed":
        return navigator.lightspeed(cmd.get("run") or NAV_RUN)
    if kind == "gravity_scoop":
        return navigator.gravity_scoop(bool(cmd.get("on", True)), cmd.get("run") or NAV_RUN)
    if kind == "use_terminal":
        return navigator.use_terminal(cmd.get("run") or NAV_RUN)
    if kind == "stand_up":
        if not snapshot()[0].get("seated"):
            return "jo seisoo"
        navigator.stop()
        threading.Thread(target=navigator._stand_up, daemon=True).start()
        return "nousee"
    if kind == "record_start":
        recorder.start()
        return "nauhoitus päällä"
    if kind == "record_stop":
        return recorder.stop() if recorder.on else "ei nauhoitusta käynnissä"
    if kind == "calibrate":
        calibrate()
        return f"{calib['px_per_deg']:.2f} / aste"
    if kind == "stop":
        navigator.stop()
    elif navigator.busy():
        navigator.stop()      # a manual move overrides navigation
    p = snapshot()[0]
    if kind != "stop" and (p.get("terminal_open") or p.get("seated")):
        # At a terminal or in a chair: get out first, then do the move.
        def free_then_move():
            try:
                navigator._free()
            except Exception as e:
                print(f"[AGENT] Getting free failed: {e}")
                return
            print(f"[AGENT] {gi.run(cmd)}")
        threading.Thread(target=free_then_move, daemon=True).start()
        return "lähtee ensin pois päätteeltä/tuolista"
    return gi.run(cmd)


def _idle_blocked(p):
    """Why Ismo shouldn't do idle things right now ('' = he may)."""
    if not IDLE:
        return "off"
    if recorder.on:
        return "recording"
    if navigator.busy() or gi.moving() or _tube_busy:
        return "busy"
    if not fresh(p, 3.0) or not p.get("pos"):
        return "no telemetry"
    if not p.get("on_ship") or p.get("in_space"):
        return "not walkable"
    if p.get("seated") or p.get("terminal_open") or p.get("carrying") or p.get("in_clonetube"):
        return "occupied"
    if not gi.game_in_front():
        return "game not in front"
    return ""


def _idle_loop():
    """Background: random strolls, look-arounds and emotes while Ismo has no task."""
    next_at = time.monotonic() + IDLE_AFTER_S
    last_busy = 0.0             # last time our own action was running
    user_moved_at = 0.0         # last time someone else moved the character
    while True:
        time.sleep(1.0)
        now = time.monotonic()
        if navigator.busy() or gi.moving():
            last_busy = now
            next_at = max(next_at, now + IDLE_GAP_S[0])
            continue
        # Movement we didn't cause (a person playing the character): leave him be.
        if now < _user_walking_until - 0.5 and now - last_busy > 3.0:
            user_moved_at = now
        p, _, _ = snapshot()
        why = _idle_blocked(p)
        quiet_from = max(_last_command_at, user_moved_at) + IDLE_AFTER_S
        if why or now < max(next_at, quiet_from, _idle_paused_until):
            continue
        kinds = list(IDLE_WEIGHTS)
        kind = random.choices(kinds, weights=[IDLE_WEIGHTS[k] for k in kinds])[0]
        try:
            if kind == "wander":
                result = navigator.wander()
                if result.startswith("ei "):        # nowhere to go: do something else
                    kind, result = "emote", None
            if kind == "emote":
                wheel = random.random() < 0.75
                direction = random.choice([0, 60, 120, 180, 240, 300]) if wheel else None
                gi.emote(direction)
                result = f"emote {'wheel ' + str(direction) + '°' if wheel else 'default'}"
            elif kind == "look":
                deg = random.choice([-1, 1]) * random.uniform(30, 120)
                result = gi.run({"kind": "turn", "degrees": deg, "desc": f"{deg:+.0f}°"})
            print(f"[AGENT] Idle: {kind}: {result}")
        except Exception as e:
            print(f"[AGENT] Idle {kind} failed: {e}")
        last_busy = time.monotonic()
        next_at = last_busy + random.uniform(*IDLE_GAP_S)


def save_place(name):
    """Stores where the player stands and looks as a named place of the current area."""
    p, _, sh = snapshot()
    if not fresh(p) or not p.get("pos"):
        return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
    if nav.ship != sh:
        nav.reload(sh)
    nav.save_place(name, p)
    print(f"[AGENT] Place saved in '{sh}': {name} at {[round(c, 1) for c in p['pos']]}")
    return f"tallennettu paikka '{name}' alueelle {sh}"


def status():
    p, st, sh = snapshot()
    p.pop("_at", None)
    return {"ship": sh, "player": p, "stations": st, "telemetry_fresh": fresh(snapshot()[0]),
            "recording": recorder.on, "recorded_samples": len(recorder.samples),
            "nav": {"ship": nav.ship, "waypoints": len(nav.nodes), "places": list(nav.places)},
            "navigator": navigator.status, "calibration": calib}

# --- HTTP server ---------------------------------------------------------------

_server_started = False


def start():
    """Starts the agent's HTTP server in background threads (once)."""
    global _server_started
    if _server_started:
        return
    _server_started = True
    _load_calib()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                msg = json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception as e:
                self._json(400, {"error": str(e)})
                return
            if self.path.startswith("/telemetry"):
                if self.client_address[0] not in ("127.0.0.1", "::1"):
                    self._json(403, {"error": "telemetry only from this computer's game"})
                    return
                _on_telemetry(msg)
                # Tells the mod how often to send: full rate only when we use it.
                if recorder.on or navigator.busy() or _tube_busy:
                    hz = TELEMETRY_HZ_ACTIVE
                elif time.monotonic() < _user_walking_until:
                    hz = TELEMETRY_HZ_LEARN      # user walking: enough samples to learn the path
                else:
                    hz = TELEMETRY_HZ_IDLE
                global _mod_action
                reply = {"hz": hz, "need_stations": not _stations_received}
                if _mod_action:
                    reply["mod_action"], _mod_action = _mod_action, None
                self._json(200, reply)
            elif self.path.startswith("/command"):
                if AGENT_TOKEN and self.headers.get("X-Agent-Token") != AGENT_TOKEN:
                    self._json(403, {"error": "wrong or missing AGENT_TOKEN"})
                    return
                try:
                    self._json(200, {"result": handle_command(msg)})
                except Exception as e:
                    self._json(500, {"error": str(e)})
            elif self.path.startswith("/save_place"):
                if self.client_address[0] not in ("127.0.0.1", "::1"):
                    self._json(403, {"error": "places are saved on the game's own computer"})
                    return
                name = " ".join(str(msg.get("name", "")).split()).lower()
                if not name:
                    self._json(400, {"error": "no name"})
                    return
                self._json(200, {"result": save_place(name)})
            else:
                self._json(404, {"error": "unknown path"})

        def do_GET(self):
            if self.path.startswith("/status"):
                self._json(200, status())
            elif self.path.startswith("/actions"):
                if AGENT_TOKEN and self.headers.get("X-Agent-Token") != AGENT_TOKEN:
                    self._json(403, {"error": "wrong or missing AGENT_TOKEN"})
                    return
                self._json(200, available_actions())
            else:
                self._json(404, {"error": "unknown path"})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((AGENT_BIND, AGENT_PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[AGENT] Listening on {AGENT_BIND}:{AGENT_PORT}")
    threading.Thread(target=_idle_loop, daemon=True).start()
    print(f"[AGENT] Idle life {'on' if IDLE else 'off (IDLE=0)'}" +
          (f": strolls and emotes after {IDLE_AFTER_S:.0f} s without a task" if IDLE else ""))


def send_command(url, cmd, timeout=3.0):
    """Client side (the bot): POSTs a command to a remote agent, returns its result text."""
    headers = {"Content-Type": "application/json"}
    if AGENT_TOKEN:
        headers["X-Agent-Token"] = AGENT_TOKEN
    req = urllib.request.Request(url.rstrip("/") + "/command", data=json.dumps(cmd).encode("utf-8"),
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        data = json.loads(e.read().decode("utf-8") or "{}")
        return f"virhe: {data.get('error', e)}"
    except OSError as e:
        return f"virhe: agentti ei vastaa ({url}): {e}"
    return data.get("result") or data.get("error", "")


def fetch_actions(url, timeout=1.0):
    """Client side (the bot): a remote agent's available_actions(); empty on any error."""
    headers = {"X-Agent-Token": AGENT_TOKEN} if AGENT_TOKEN else {}
    try:
        req = urllib.request.Request(url.rstrip("/") + "/actions", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError) as e:
        print(f"[AGENT] No action list from {url}: {e}")
        return {"where": "", "actions": []}


def _cli_save_place(name):
    """python agent.py --save-place <name>: asks the running agent on this computer
    to save where you stand in the game as a named place."""
    req = urllib.request.Request(f"http://127.0.0.1:{AGENT_PORT}/save_place",
                                 data=json.dumps({"name": name}).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            print(json.loads(r.read().decode("utf-8")).get("result"))
    except OSError as e:
        sys.exit(f"Agent not reachable on port {AGENT_PORT} (is the bot or agent.py running?): {e}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--save-place":
        _cli_save_place(" ".join(sys.argv[2:]))
        sys.exit(0)
    start()
    print("[AGENT] Running. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        navigator.stop()
        sys.exit(0)
