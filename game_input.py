"""Voice-controlled movement: "Ismo, liiku eteenpäin" presses keys in the game.

Windows (SendInput scan codes) and macOS (Quartz events, for the game running
under Wine via CrossOver/Whisky). Input is only sent while the game is in front,
so a command never types "wwww" into some other program; switching away
mid-move releases the keys.

Runs on the computer whose game it controls (inside the agent).

Env:
  MOVE_WINDOW      window title / app name to require in front (default "Void Crew";
                   on a Mac also "wine"; several with "|"; empty = any window)
  MOVE_SECONDS     how long one "liiku" holds the key (default 1.0)
  MOVE_MAX_S       cap for "liiku eteenpäin 5 sekuntia" (default 10)
  TURN_PIXELS_90   mouse movement for a 90° turn in manual "käänny" commands (default 600)
"""
import os
import re
import sys
import time
import ctypes
import threading

MOVE_WINDOW = os.environ.get("MOVE_WINDOW", "Void Crew")
MOVE_SECONDS = float(os.environ.get("MOVE_SECONDS", "1.0"))
MOVE_MAX_S = float(os.environ.get("MOVE_MAX_S", "10"))
TURN_PIXELS_90 = int(os.environ.get("TURN_PIXELS_90", "600"))

# --- What was said -> what to press -------------------------------------------

_WALK = re.compile(r"\b(liik\w*|men\w*|mee|kävel\w*|kävel|siirr\w*|siirry|astu\w*|kulje\w*|juoks\w*|juokse|juoskaa)\b")
_RUN = re.compile(r"\b(juoks\w*|juokse|juoskaa)\b")
_TURN = re.compile(r"\b(käänn\w*|käänny|käänty\w*|kääntyy)\b")
_JUMP = re.compile(r"\b(hypp\w*|hyppää|hyppy)\b")
_STOP = re.compile(r"\b(seis|pysähdy\w*|pysähty\w*|pysäytä|stop|stoppaa)\b")

_DIRS = [
    (re.compile(r"\b(eteen\w*|suoraan)\b"), "w", "eteenpäin"),
    (re.compile(r"\b(taak\w*|taaksepäin|peruuta\w*|peruu\w*)\b"), "s", "taaksepäin"),
    (re.compile(r"\b(vase\w*|vasemmal\w*)\b"), "a", "vasemmalle"),
    (re.compile(r"\b(oike\w*|oikeal\w*|oikeel\w*)\b"), "d", "oikealle"),
]
_AROUND = re.compile(r"\b(ympäri|ympäriinsä|takaisin)\b")

_NUMBER_WORDS = {
    "yksi": 1, "yhden": 1, "yks": 1, "kaksi": 2, "kahden": 2, "kaks": 2,
    "kolme": 3, "kolmen": 3, "neljä": 4, "neljän": 4, "viisi": 5, "viiden": 5,
    "viis": 5, "kuusi": 6, "kuuden": 6, "kuus": 6, "seitsemän": 7, "seittemän": 7,
    "kahdeksan": 8, "kaheksan": 8, "yhdeksän": 9, "yheksän": 9, "kymmenen": 10,
}


def _duration(text):
    """Seconds asked for ("3 sekuntia", "kolme sekuntia", "vähän", "pitkään"), else default."""
    m = re.search(r"\b(\d+(?:[.,]\d+)?)\b", text)
    secs = None
    if m:
        secs = float(m.group(1).replace(",", "."))
    else:
        for w in text.split():
            if w in _NUMBER_WORDS:
                secs = float(_NUMBER_WORDS[w])
                break
    if secs is None:
        if re.search(r"\b(vähän|hieman|vähäsen|pikkusen|pikkasen)\b", text):
            secs = MOVE_SECONDS * 0.4
        elif re.search(r"\b(paljon|pitkään|pitkälle|kauas|reilusti)\b", text):
            secs = MOVE_SECONDS * 3
        else:
            secs = MOVE_SECONDS
    return max(0.1, min(secs, MOVE_MAX_S))


# Posts on the ship, by spoken word -> target name the agent resolves against the
# ship's stations (module/chair type names). Qualifiers pick one of several turrets.
_TARGETS = [
    (re.compile(r"\b(ruori\w*|ohjaa\w*|ohjaim\w*|ohjausp\w*|ohjat|ohjiin|ohjaks\w*|kuski\w*|kuskin\w*|pilot\w*|helm\w*)\b"), "helm"),
    (re.compile(r"\b(tyk\w*|tykkiin|tornii\w*|torni\w*|turret\w*|gunner\w*|ampuja\w*)\b"), "turret"),
    (re.compile(r"\b(fabri\w*|tulosti\w*|valmista\w*)\b"), "fabricator"),
    (re.compile(r"\b(kartal\w*|kartta\w*|navig\w*|tähtikart\w*)\b"), "map"),
]
_QUALIFIERS = {
    "left": r"\b(vase\w*)\b", "right": r"\b(oike\w*)\b",
    "front": r"\b(etu\w*|edess\w*|edempä\w*)\b", "back": r"\b(taka\w*|perä\w*)\b",
    "top": r"\b(ylä\w*|ylempä\w*|ylös)\b", "bottom": r"\b(ala\w+|alempa\w*)\b",   # not bare "ala" (= "start", as in "ala pilotiksi")
    "1": r"\b(eka\w*|ensimm\w*|yksi|ykkö\w*|1)\b", "2": r"\b(toka\w*|toise\w*|kaksi|kakko\w*|2)\b",
    "3": r"\b(kolma\w*|kolme|kolmo\w*|3)\b", "4": r"\b(neljä\w*|nelo\w*|4)\b",
}
# Moving verbs plus role phrasing: "mee pilotiksi", "rupea ampujaksi", "ota ohjat".
_GOTO_VERB = re.compile(r"\b(men\w*|mee|mene|kävel\w*|juoks\w*|juokse|siirr\w*|siirry|istu\w*|hyppää|ota|mars"
                        r"|ala|rupe\w*|ryhdy|ole|toimi"
                        r"|vei|mei|mees|meep)\b")   # common mishearings of "mee"
# "Into/onto/as" case endings: "tykkiin", "ruoriin", "tykille", "pilotiksi". With one
# of these the target alone is a command ("Ismo, vasempaan tykkiin") — no verb needed,
# while "Ismo, mitä mieltä olet tykistä" isn't.
_DIRECTIONAL_CASE = re.compile(r"(iin|een|aan|ään|hin|lle|ksi|kse|ks)$")
# "Ismo, mene vasempaan" + pause + "tykkiin": the post is still coming.
_PENDING_QUAL = re.compile(r"\b(vasempaan|oikeaan|oikeeseen|etummaiseen|etu\w*seen|takimmaiseen|taka\w*seen"
                           r"|ensimmäiseen|ekaan|toiseen|tokaan|kolmanteen|ylempään|alempaan)\b")
_REC_START = re.compile(r"\b(aloita|ala|käynnistä)\s+(nauhoi\w*|tallenn\w*)|\bnauhoita\b")
_REC_STOP = re.compile(r"\b(lopeta|lopetan|lopetetaan|pysäytä|seis)\s+(nauhoi\w*|tallenn\w*)|\bnauhoitus\s+(loppu|valmis|seis)\b|\btallenna\b")


def parse(text_clean):
    """Movement command in a lowercased, punctuation-free transcript, or None.

    Returns a dict: {"kind": "stop"} | {"kind": "jump"} |
    {"kind": "move", "keys": [...], "secs": float, "run": bool, "desc": str} |
    {"kind": "turn", "degrees": int, "desc": str}  (negative = left) |
    {"kind": "goto", "target": str, "qualifiers": [...], "run": bool, "desc": str} |
    {"kind": "record_start"} | {"kind": "record_stop"}
    """
    if _REC_STOP.search(text_clean):
        return {"kind": "record_stop"}
    if _REC_START.search(text_clean):
        return {"kind": "record_start"}
    if _STOP.search(text_clean):
        return {"kind": "stop"}

    verb = _GOTO_VERB.search(text_clean)
    for rx, target in _TARGETS:
        m = rx.search(text_clean)
        if m and (verb or _DIRECTIONAL_CASE.search(m.group(1))):
            quals = [q for q, pat in _QUALIFIERS.items() if re.search(pat, text_clean)]
            return {"kind": "goto", "target": target, "qualifiers": quals,
                    "run": bool(_RUN.search(text_clean)), "desc": m.group(1)}
    if verb and _PENDING_QUAL.search(text_clean):
        return {"kind": "goto_pending"}     # "mene vasempaan ..." — wait for the next words

    if _TURN.search(text_clean):
        if _AROUND.search(text_clean):
            return {"kind": "turn", "degrees": 180, "desc": "ympäri"}
        left = re.search(r"\b(vase\w*)\b", text_clean)
        right = re.search(r"\b(oike\w*)\b", text_clean)
        if left or right:
            deg = 90
            if re.search(r"\b(vähän|hieman|vähäsen|pikkusen|pikkasen)\b", text_clean):
                deg = 30
            return {"kind": "turn", "degrees": -deg if left else deg,
                    "desc": "vasemmalle" if left else "oikealle"}
        return None

    walk = _WALK.search(text_clean)
    if walk:
        found = [(m.start(), key, name) for rx, key, name in _DIRS
                 for m in [rx.search(text_clean)] if m]
        if found:
            found.sort()
            return {"kind": "move", "keys": [k for _, k, _ in found],
                    "secs": _duration(text_clean), "run": bool(_RUN.search(text_clean)),
                    "desc": " ja ".join(n for _, _, n in found)}

    if _JUMP.search(text_clean):
        return {"kind": "jump"}
    return None

# --- Sending input: one backend per OS ----------------------------------------
#
# Both expose: _press(names, up), _mouse_move(dx, dy), _front_title() and
# _held(names). Keys are named ("w", "shift", "f"...), mapped per OS.

_IS_WINDOWS = sys.platform == "win32"
_IS_MAC = sys.platform == "darwin"
KEY_NAMES = ("w", "a", "s", "d", "space", "shift", "e", "f", "r", "q", "ctrl", "tab")

if _IS_WINDOWS:
    # SendInput with hardware scan codes, which Unity reads like a real keyboard.
    from ctypes import wintypes

    INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
    KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE = 0x0002, 0x0008
    MOUSEEVENTF_MOVE = 0x0001
    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    _user32.SendInput.restype = wintypes.UINT
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    _user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
    _user32.GetAsyncKeyState.restype = ctypes.c_short

    # Scan codes (set 1) for sending; virtual keys for reading what the user holds.
    _SCAN = {"w": 0x11, "a": 0x1E, "s": 0x1F, "d": 0x20, "space": 0x39, "shift": 0x2A,
             "e": 0x12, "f": 0x21, "r": 0x13, "q": 0x10, "ctrl": 0x1D, "tab": 0x0F}
    _VK = {"w": 0x57, "a": 0x41, "s": 0x53, "d": 0x44, "space": 0x20, "shift": 0xA0,
           "e": 0x45, "f": 0x46, "r": 0x52, "q": 0x51, "ctrl": 0xA2, "tab": 0x09,
           "lmb": 0x01, "rmb": 0x02}

    def _send(*inputs):
        arr = (INPUT * len(inputs))(*inputs)
        _user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))

    def _press(names, up=False):
        flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if up else 0)
        _send(*[INPUT(type=INPUT_KEYBOARD, u=_INPUTUNION(ki=KEYBDINPUT(0, _SCAN[n], flags, 0, 0)))
                for n in names])

    def _mouse_move(dx, dy=0):
        _send(INPUT(type=INPUT_MOUSE, u=_INPUTUNION(mi=MOUSEINPUT(int(dx), int(dy), 0, MOUSEEVENTF_MOVE, 0, 0))))

    def _front_title():
        buf = ctypes.create_unicode_buffer(256)
        _user32.GetWindowTextW(_user32.GetForegroundWindow(), buf, 256)
        return buf.value

    def _held():
        return [n for n, vk in _VK.items() if _user32.GetAsyncKeyState(vk) & 0x8000]

elif _IS_MAC:
    # Quartz events (pyobjc). The game runs in Wine (CrossOver/Whisky), which reads
    # them like a real keyboard/mouse. Needs Accessibility permission for the
    # terminal/Python that runs this (System Settings > Privacy & Security).
    import Quartz
    from AppKit import NSWorkspace

    # macOS virtual key codes (ANSI layout positions, so WASD stays WASD on any layout).
    _MACKEY = {"w": 13, "a": 0, "s": 1, "d": 2, "space": 49, "shift": 56,
               "e": 14, "f": 3, "r": 15, "q": 12, "ctrl": 59, "tab": 48}
    _src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    _held_flags = set()

    def _press(names, up=False):
        for n in names:
            code = _MACKEY[n]
            if n in ("shift", "ctrl"):
                # Modifiers are flag changes on macOS, not plain key presses.
                flag = Quartz.kCGEventFlagMaskShift if n == "shift" else Quartz.kCGEventFlagMaskControl
                _held_flags.discard(flag) if up else _held_flags.add(flag)
                ev = Quartz.CGEventCreateKeyboardEvent(_src, code, not up)
                Quartz.CGEventSetType(ev, Quartz.kCGEventFlagsChanged)
            else:
                ev = Quartz.CGEventCreateKeyboardEvent(_src, code, not up)
            flags = 0
            for f in _held_flags:
                flags |= f
            Quartz.CGEventSetFlags(ev, flags)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def _mouse_move(dx, dy=0):
        # A mouse-moved event at the current cursor spot carrying the delta: Wine
        # turns the delta into raw mouse movement while the game captures the cursor.
        here = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        ev = Quartz.CGEventCreateMouseEvent(_src, Quartz.kCGEventMouseMoved, here, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventDeltaX, int(dx))
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventDeltaY, int(dy))
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def _front_title():
        """Front app's name + its window titles (titles need Screen Recording
        permission; without it the app name alone is used)."""
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is None:
            return ""
        parts = [str(app.localizedName() or "")]
        try:
            pid = app.processIdentifier()
            wins = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
                Quartz.kCGNullWindowID) or []
            parts += [str(w.get("kCGWindowName") or "") for w in wins if w.get("kCGWindowOwnerPID") == pid]
        except Exception:
            pass
        return " ".join(parts)

    def _held():
        state = Quartz.kCGEventSourceStateHIDSystemState
        held = [n for n, code in _MACKEY.items() if Quartz.CGEventSourceKeyState(state, code)]
        if Quartz.CGEventSourceButtonState(state, Quartz.kCGMouseButtonLeft):
            held.append("lmb")
        if Quartz.CGEventSourceButtonState(state, Quartz.kCGMouseButtonRight):
            held.append("rmb")
        return held

else:
    def _press(names, up=False):
        pass

    def _mouse_move(dx, dy=0):
        pass

    def _front_title():
        return ""

    def _held():
        return []

_SUPPORTED = _IS_WINDOWS or _IS_MAC

# Window/app to require in front. On Windows the window title is "Void Crew". On a
# Mac under Wine the front app is often called "wine64-preloader" (Whisky) or
# "Void Crew" (CrossOver), so by default either matches; set MOVE_WINDOW to override.
_FRONT_MATCH = [w.strip().lower() for w in (MOVE_WINDOW or "").split("|") if w.strip()]
if _IS_MAC and os.environ.get("MOVE_WINDOW") is None:
    _FRONT_MATCH = ["void crew", "wine"]

# --- Low-level helpers for the agent (navigator / recorder) --------------------


def key_down(name):
    _press([name])


def key_up(name):
    _press([name], up=True)


def mouse_move(dx, dy=0):
    """Relative mouse move (look around), only while the game is in front."""
    if game_in_front() and (dx or dy):
        _mouse_move(dx, dy)


def keys_held():
    """Names of keys the user is holding right now (for recording demos)."""
    try:
        return _held()
    except Exception:
        return []


def game_in_front():
    """True if the game is the front window/app (always True if MOVE_WINDOW is empty)."""
    if not _SUPPORTED:
        return False
    if not _FRONT_MATCH:
        return True
    try:
        title = _front_title().lower()
    except Exception:
        return False
    return any(m in title for m in _FRONT_MATCH)

# --- Running commands ---------------------------------------------------------

_lock = threading.Lock()
_cancel = threading.Event()
_worker = None


def moving():
    return _worker is not None and _worker.is_alive()


def stop():
    """Cancels the current move/turn; its thread releases the keys."""
    _cancel.set()
    w = _worker
    if w is not None and w is not threading.current_thread():
        w.join(timeout=1.0)


def run(cmd):
    """Starts a parsed command in the background (replacing any running one).

    Returns a short status string for the log.
    """
    global _worker
    if cmd["kind"] == "stop":
        stop()
        return "pysähdyttiin"
    if not _SUPPORTED:
        return f"ohitettu: ei tuettu käyttöjärjestelmä ({sys.platform})"
    if not game_in_front():
        return f"ohitettu: '{MOVE_WINDOW}' ei ole edessä"
    with _lock:
        stop()
        _cancel.clear()
        _worker = threading.Thread(target=_execute, args=(cmd,), daemon=True)
        _worker.start()
    if cmd["kind"] == "move":
        return f"{'juoksee' if cmd['run'] else 'liikkuu'} {cmd['desc']} {cmd['secs']:.1f} s"
    if cmd["kind"] == "turn":
        return f"kääntyy {cmd['desc']}"
    return "hyppää"


def _execute(cmd):
    if cmd["kind"] == "jump":
        _press(["space"])
        time.sleep(0.08)
        _press(["space"], up=True)
    elif cmd["kind"] == "turn":
        # In small steps: one huge mouse delta is often clamped or ignored.
        total = round(TURN_PIXELS_90 * cmd["degrees"] / 90)
        steps = max(1, abs(total) // 20)
        done = 0
        for i in range(1, steps + 1):
            if _cancel.is_set() or not game_in_front():
                break
            target = round(total * i / steps)
            _mouse_move(target - done)
            done = target
            time.sleep(0.01)
    elif cmd["kind"] == "move":
        keys = list(cmd["keys"]) + (["shift"] if cmd["run"] else [])
        _press(keys)
        try:
            end = time.monotonic() + cmd["secs"]
            while time.monotonic() < end:
                if _cancel.wait(0.05) or not game_in_front():
                    break
        finally:
            _press(list(reversed(keys)), up=True)
