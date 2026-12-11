"""Presses keys and moves the mouse in the game, for the agent's actions
(walk, turn, jump; the decision model in ismo.py picks which).

Windows (SendInput scan codes) and macOS (Quartz events, for the game running
under Wine via CrossOver/Whisky). Input is only sent while the game is in front,
so a command never types "wwww" into some other program; switching away
mid-move releases the keys.

Runs on the computer whose game it controls (inside the agent).

Env:
  MOVE_WINDOW      window title / app name to require in front (default "Void Crew";
                   on a Mac also "wine"; several with "|"; empty = any window)
  TURN_PIXELS_90   mouse movement for a 90° turn in the "käänny" actions (default 600)
  EMOTE_KEY        the game's emote key ("Salute" in its controls; default "v"): a tap plays
                   the default emote, holding it opens the emote wheel
  EMOTE_WHEEL_PX   how far to move the cursor out from the wheel's centre to pick (default 220)
"""
import os
import sys
import time
import ctypes
import threading

MOVE_WINDOW = os.environ.get("MOVE_WINDOW", "Void Crew")
TURN_PIXELS_90 = int(os.environ.get("TURN_PIXELS_90", "600"))
EMOTE_KEY = os.environ.get("EMOTE_KEY", "v").strip().lower()
EMOTE_WHEEL_PX = int(os.environ.get("EMOTE_WHEEL_PX", "220"))

# --- Sending input: one backend per OS ----------------------------------------
#
# Both expose: _press(names, up), _mouse_move(dx, dy), _front_title() and
# _held(names). Keys are named ("w", "shift", "f"...), mapped per OS.

_IS_WINDOWS = sys.platform == "win32"
_IS_MAC = sys.platform == "darwin"
KEY_NAMES = ("w", "a", "s", "d", "space", "shift", "e", "f", "r", "q", "ctrl", "tab", "v")

if _IS_WINDOWS:
    # SendInput with hardware scan codes, which Unity reads like a real keyboard.
    from ctypes import wintypes

    INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
    KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE = 0x0002, 0x0008
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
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
             "e": 0x12, "f": 0x21, "r": 0x13, "q": 0x10, "ctrl": 0x1D, "tab": 0x0F, "v": 0x2F}
    _VK = {"w": 0x57, "a": 0x41, "s": 0x53, "d": 0x44, "space": 0x20, "shift": 0xA0,
           "e": 0x45, "f": 0x46, "r": 0x52, "q": 0x51, "ctrl": 0xA2, "tab": 0x09, "v": 0x56,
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

    def _pointer_move(dx, dy=0):
        # With the cursor shown (a wheel menu open), relative moves move the cursor too.
        _mouse_move(dx, dy)

    def _mouse_button(up=False):
        flag = MOUSEEVENTF_LEFTUP if up else MOUSEEVENTF_LEFTDOWN
        _send(INPUT(type=INPUT_MOUSE, u=_INPUTUNION(mi=MOUSEINPUT(0, 0, 0, flag, 0, 0))))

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
               "e": 14, "f": 3, "r": 15, "q": 12, "ctrl": 59, "tab": 48, "v": 9}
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

    def _pointer_move(dx, dy=0):
        # Moves the visible cursor itself (a wheel menu open): _mouse_move only
        # carries a delta at the same spot, which the game reads as looking around.
        here = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        to = Quartz.CGPointMake(here.x + dx, here.y + dy)
        Quartz.CGWarpMouseCursorPosition(to)
        ev = Quartz.CGEventCreateMouseEvent(_src, Quartz.kCGEventMouseMoved, to, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventDeltaX, int(dx))
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGMouseEventDeltaY, int(dy))
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def _mouse_button(up=False):
        here = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        kind = Quartz.kCGEventLeftMouseUp if up else Quartz.kCGEventLeftMouseDown
        ev = Quartz.CGEventCreateMouseEvent(_src, kind, here, Quartz.kCGMouseButtonLeft)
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

    def _pointer_move(dx, dy=0):
        pass

    def _mouse_button(up=False):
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


def mouse_click(hold_s=0.08):
    """Left click (pick up / put down a carried object), only while the game is in front."""
    if not game_in_front():
        return False
    _mouse_button()
    time.sleep(hold_s)
    _mouse_button(up=True)
    return True


def emote(direction_deg=None):
    """Plays an emote. direction_deg None: a tap of EMOTE_KEY (the default emote).
    Otherwise holds the key to open the emote wheel (6 emotes from the character's
    loadout), moves the cursor out that way from the centre (0 = up, clockwise) and
    lets go, which plays the emote under the cursor. Blocks ~1 s. False if the game
    isn't in front."""
    import math
    if not _SUPPORTED or not game_in_front():
        return False
    if direction_deg is None:
        _press([EMOTE_KEY])
        time.sleep(0.1)
        _press([EMOTE_KEY], up=True)
        return True
    _press([EMOTE_KEY])
    try:
        time.sleep(0.3)      # the wheel opens and the cursor appears at its centre
        rad = math.radians(direction_deg)
        tx, ty = EMOTE_WHEEL_PX * math.sin(rad), -EMOTE_WHEEL_PX * math.cos(rad)   # screen y grows down
        steps, done_x, done_y = 10, 0, 0
        for i in range(1, steps + 1):
            if not game_in_front():
                break
            x, y = round(tx * i / steps), round(ty * i / steps)
            _pointer_move(x - done_x, y - done_y)
            done_x, done_y = x, y
            time.sleep(0.02)
        time.sleep(0.35)     # past the wheel's short-click time, with a slot highlighted
    finally:
        _press([EMOTE_KEY], up=True)
    return True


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
