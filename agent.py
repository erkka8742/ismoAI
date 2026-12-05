"""Void Crew AI agent: sees the player through the IsmoLink mod, walks between posts.

Runs on the PC whose game it controls (for now this one; later the AI's own PC).
  * POST /telemetry   from the mod: {"type": "player"|"stations", ...} (10 Hz)
  * POST /command     from the Ismo bot: a command dict from game_input.parse()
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
FINAL_RADIUS = 0.35     # m: post's stand point counts as reached
LOOKAHEAD = 1.2         # m: steer toward the route point this far ahead (pure pursuit)
LOOKAHEAD_RUN = 2.0     # m: same while running (faster -> look further ahead)
NAV_RUN = os.environ.get("NAV_RUN", "1") != "0"   # goto runs (shift) unless NAV_RUN=0
APPROACH_DIST = 1.5     # m: from here on, careful short steps to the post
WALK_SPEED = 3.5        # m/s without shift (used to size the final steps)
FACE_TOLERANCE = 25.0   # deg: walk only when roughly facing the waypoint
EYE_HEIGHT = 1.6        # m above the feet, for aiming at a chair's clicker
STUCK_S = 2.0           # s without getting closer -> try to unstick
TELEMETRY_HZ_ACTIVE = 10   # mod send rate while recording / walking
TELEMETRY_HZ_LEARN = 5     # while the user walks around the ship (passive map learning)
TELEMETRY_HZ_IDLE = 2      # otherwise (keeps the game's FPS cost low)
SIT_TIMEOUT_S = 4.0

# --- Shared state (written by the HTTP thread, read by the navigator) ---------

_state_lock = threading.Lock()
player = {}           # latest "player" telemetry (+ "_at": monotonic receive time)
stations = []         # latest station list
ship = ""             # ship name, keys the nav data
_stations_received = False   # asks the mod for the list until it arrives once
_user_walking_until = 0.0    # monotonic time; the user moved recently -> faster telemetry
_tick = threading.Condition()


def _on_telemetry(msg):
    global ship, stations, _stations_received, _user_walking_until
    kind = msg.get("type")
    if kind == "stations":
        _stations_received = True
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
        recorder.sample(msg)
        with _tick:
            _tick.notify_all()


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


def _hdist(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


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

    def _link(self, i, j, jump=False):
        if i == j:
            return
        c = _dist(self.nodes[i], self.nodes[j])
        self.edges[i][j] = c
        self.edges[j][i] = c
        if jump:
            self.jump_edges.add((min(i, j), max(i, j)))

    def _waypoint_for(self, pos):
        """Existing waypoint within MERGE_RADIUS on the same floor, or a new one."""
        near = self.near(pos, MERGE_RADIUS, MAX_STEP_DY / 2)
        return near[0] if near else self._add(pos)

    def _add_trace(self, samples):
        last, last_s, jumped = None, None, False
        for s in samples:
            walking = s.get("pos") and s.get("on_ship") and not s.get("in_space") and not s.get("seated")
            broken = last_s is not None and (s["t"] - last_s["t"] > 1.0 or
                                             (s.get("pos") and _dist(s["pos"], last_s["pos"]) > MAX_SAMPLE_STEP))
            if not walking or broken:
                # Break the chain: seated, EVA, a gap in the data, or a teleport (respawn, stand-up).
                last, jumped = None, False
                last_s = s if walking else None
                if walking:
                    last = self._waypoint_for(s["pos"])
                continue
            last_s = s
            jumped = jumped or "space" in s.get("keys", [])
            if last is None:
                last = self._waypoint_for(s["pos"])
            elif _dist(self.nodes[last], s["pos"]) >= NODE_SPACING:
                n = self._waypoint_for(s["pos"])
                self._link(last, n, jumped)
                last, jumped = n, False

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


def find_station(target, qualifiers, pos):
    """Station dict for a spoken target, or None. Several matches -> qualifiers, else nearest."""
    _, sts, _ = snapshot()
    words = TARGET_TYPES.get(target, (target,))
    hits = [s for s in sts if s.get("stand")
            and any(w in (s.get("module_type", "") + " " + s.get("module", "") + " " + s.get("chair", "")).lower() for w in words)]
    if not hits:
        return None
    if len(hits) > 1 and qualifiers:
        hits = _pick_by_qualifiers(hits, qualifiers) or hits
    return min(hits, key=lambda s: _dist(s["stand"], pos))


def _pick_by_qualifiers(hits, quals):
    """Narrows several same-type posts with spoken left/right/front/back/top/bottom/1-4.

    Ship axes: +x right, +y up, +z forward (Unity convention; check against the
    ship once and flip here if needed).
    """
    hits = list(hits)
    axis = {"left": (0, False), "right": (0, True), "bottom": (1, False), "top": (1, True),
            "back": (2, False), "front": (2, True)}
    for q in quals:
        if q in axis:
            i, high = axis[q]
            hits.sort(key=lambda s: s["pos"][i], reverse=high)
            hits = hits[:max(1, len(hits) // 2)]
        elif q.isdigit():
            hits.sort(key=lambda s: (s["pos"][2] * -1, s["pos"][0]))   # front to back, then left to right
            k = int(q) - 1
            if k < len(hits):
                hits = [hits[k]]
    return hits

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

    def goto(self, target, qualifiers=(), run=None):
        p, _, sh = snapshot()
        if not fresh(p):
            return "ei telemetriaa (peli ei käynnissä tai modi vanha?)"
        if not gi.game_in_front():
            return f"ohitettu: '{gi.MOVE_WINDOW}' ei ole edessä"
        if nav.ship != sh:
            nav.reload(sh)
        st = find_station(target, qualifiers, p["pos"])
        if st is None:
            return f"ei löydy asemaa '{target}'"
        if p.get("seated") and p["seated"] == st.get("module"):
            return "jo siellä"
        self.stop()
        gi.stop()
        self._cancel.clear()
        run = NAV_RUN if run is None else run
        self._thread = threading.Thread(target=self._run, args=(st, run), daemon=True)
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
            spot = nav.sit_spots.get(st.get("module"))
            goal = spot["pos"] if spot else st["stand"]
            for attempt in range(4):           # replan after hitting a blocked link
                p, _, _ = snapshot()
                route = self._plan(p["pos"], goal)
                if route is None:
                    self.status = "no route"
                    print(f"[AGENT] No route to {st.get('module')} from {[round(c, 1) for c in p['pos']]}: "
                          f"I haven't seen anyone walk here yet — walk from here to a post once and I'll learn it")
                    return
                print(f"[AGENT] Route to {st.get('module')}: {len(route)} waypoints")
                route.insert(0, {"pos": list(p["pos"]), "id": None, "jump": False})   # starts where we stand
                self._blocked_link = False
                if self._follow(route, run):
                    break
                if not self._blocked_link:
                    self.status = "failed"
                    return
            else:
                self.status = "failed"
                return
            self._release()
            if self._sit(st):
                self.status = "arrived"
                print(f"[AGENT] Seated at {st.get('module')}")
            else:
                self.status = "arrived (not seated)"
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
        jumped = set()
        idx = 0                      # current segment
        walking = False
        best_prog, best_at, unstick = -1.0, time.monotonic(), 0

        def locate(pos):
            """(segment, progress in metres along the route) of the closest point, searching ahead only."""
            nonlocal idx
            best = None
            for i in range(idx, min(idx + 4, len(seg_len))):
                a, b = pts[i], pts[i + 1]
                L = seg_len[i] or 1e-6
                t = max(0.0, min(1.0, ((pos[0] - a[0]) * (b[0] - a[0]) + (pos[2] - a[2]) * (b[2] - a[2])) / (L * L)))
                cx, cz = a[0] + t * (b[0] - a[0]), a[2] + t * (b[2] - a[2])
                dd = math.hypot(pos[0] - cx, pos[2] - cz)
                if best is None or dd < best[0] - 0.05:
                    best = (dd, i, sum(seg_len[:i]) + t * L)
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
            look = point_at(min(total, prog + (LOOKAHEAD_RUN if run and remaining > 4 else LOOKAHEAD)))
            err = aim_err(p, look)
            _dbg("follow", p, seg=idx, prog=prog, rem=remaining, err=err, walking=walking)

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
            if run and remaining < 4:
                gi.key_up("shift")
            for j in jumps - jumped:
                if sum(seg_len[:j - 1]) - 0.5 < prog < sum(seg_len[:j]):
                    jumped.add(j)
                    gi.key_down("space"); time.sleep(0.08); gi.key_up("space")

            if prog > best_prog + 0.2:
                best_prog, best_at = prog, time.monotonic()
            elif time.monotonic() - best_at > STUCK_S:
                unstick += 1
                if unstick > 3:
                    # Probably a link through a wall: remember it as blocked so the
                    # next plan goes around (the caller replans from here).
                    a, b = route[idx].get("id"), route[min(idx + 1, len(route) - 1)].get("id")
                    if a is not None and b is not None and a != b:
                        nav.block(a, b)
                        self._blocked_link = True
                        print("[AGENT] Stuck, marking this link blocked and replanning")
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

    def _find_clicker(self, st, aim):
        """Aims at the chair's clicker, then searches until the crosshair is on it.

        The clicker's reported position isn't exactly where its hit box is, so the
        computed aim can be off. The mod reports what the crosshair hovers, so:
        pan smoothly right and left (a few pitch levels), stop when the crosshair
        hits the clicker, back up a little if we overshot. The direction that
        worked is remembered per post, so next time it aims right there.
        """
        learned = calib.get("clicker_aim", {}).get(st.get("module") or st.get("chair"))
        spot = nav.sit_spots.get(st.get("module"))
        if learned:
            self._aim_at(learned)
        elif spot and _hdist(snapshot()[0]["pos"], spot["pos"]) < 0.6:
            # Standing where the user stood: look where they looked.
            self._turn_to(lambda q: (_wrap(spot["yaw"] - q["yaw"]), spot["pitch"] - q.get("pitch", 0)),
                          tolerance=2.0, tries=6)
        else:
            self._aim_at(aim)
        p = _next(_next(snapshot()[0]))          # hover updates with the next samples
        if self._on_clicker(p):
            self._remember_aim(st, p, aim)
            return True
        base_yaw, base_pitch = p["yaw"], p.get("pitch", 0)
        step = 2.5                                # degrees per telemetry tick while panning
        for dp in (0, 7, -7, 14):
            # Level dp: go to the right edge, then pan across to the left edge.
            self._turn_to(lambda q: (_wrap(base_yaw + 10 - q["yaw"]), base_pitch + dp - q.get("pitch", 0)),
                          tolerance=3.0, tries=3)
            for direction, span in ((1, 40), (-1, 80)):
                moved = 0.0
                while moved < span and not self._cancelled():
                    self._look(direction * step, 0, max_deg=step)
                    moved += step
                    p = _next(p)
                    if self._on_clicker(p):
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
            if self._on_clicker(p):
                return True
            self._look(-direction * step / 2, 0)
            p = self._settled_sample(0.4)
        return self._on_clicker(p)

    def _remember_aim(self, st, p, aim):
        """Stores the look point that hit the clicker (same distance as the reported clicker)."""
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


def handle_command(cmd):
    """Runs one command dict (from game_input.parse). Returns a short status text."""
    kind = cmd.get("kind")
    if kind == "goto":
        return navigator.goto(cmd["target"], cmd.get("qualifiers", []), cmd.get("run") or NAV_RUN)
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
    return gi.run(cmd)


def status():
    p, st, sh = snapshot()
    p.pop("_at", None)
    return {"ship": sh, "player": p, "stations": st, "telemetry_fresh": fresh(snapshot()[0]),
            "recording": recorder.on, "recorded_samples": len(recorder.samples),
            "nav": {"ship": nav.ship, "waypoints": len(nav.nodes)},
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
                if recorder.on or navigator.busy():
                    hz = TELEMETRY_HZ_ACTIVE
                elif time.monotonic() < _user_walking_until:
                    hz = TELEMETRY_HZ_LEARN      # user walking: enough samples to learn the path
                else:
                    hz = TELEMETRY_HZ_IDLE
                self._json(200, {"hz": hz, "need_stations": not _stations_received})
            elif self.path.startswith("/command"):
                if AGENT_TOKEN and self.headers.get("X-Agent-Token") != AGENT_TOKEN:
                    self._json(403, {"error": "wrong or missing AGENT_TOKEN"})
                    return
                try:
                    self._json(200, {"result": handle_command(msg)})
                except Exception as e:
                    self._json(500, {"error": str(e)})
            else:
                self._json(404, {"error": "unknown path"})

        def do_GET(self):
            if self.path.startswith("/status"):
                self._json(200, status())
            else:
                self._json(404, {"error": "unknown path"})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((AGENT_BIND, AGENT_PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[AGENT] Listening on {AGENT_BIND}:{AGENT_PORT}")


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


if __name__ == "__main__":
    start()
    print("[AGENT] Running. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        navigator.stop()
        sys.exit(0)
