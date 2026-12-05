"""The ship computer: a snarky English-speaking ship AI for Void Crew.

Native voice-to-voice: the crew's recorded utterance goes straight to a
speech-to-speech model, which answers with audio (no separate STT/TTS).

Providers, picked automatically:
  * Qwen Omni realtime (Alibaba Cloud Model Studio, Singapore) when
    DASHSCOPE_API_KEY and DASHSCOPE_WORKSPACE_ID are set.
  * openai/gpt-audio-mini through OpenRouter otherwise (and as a fallback if
    a Qwen call fails).

All audio out is 24 kHz 16-bit mono PCM, written to WAV files for playback.
Fixed callout phrases ("Left shield down!") are generated once and cached.
"""
import os
import io
import json
import time
import wave
import base64
import hashlib
import urllib.request
import urllib.error

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.environ.get("SHIP_OPENROUTER_MODEL", "openai/gpt-audio-mini")
OPENROUTER_VOICE = os.environ.get("SHIP_OPENROUTER_VOICE", "sage")

QWEN_MODEL = os.environ.get("SHIP_QWEN_MODEL", "qwen3.8-omni-flash-realtime")
QWEN_VOICE = os.environ.get("SHIP_QWEN_VOICE", "Tina")

OUT_RATE = 24000          # both providers return 24 kHz PCM16 mono
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ship_cache")
REPLY_DIR = os.path.join(CACHE_DIR, "replies")

PERSONA = """You are SHIP, the onboard computer of the crew's spaceship in the co-op space game Void Crew.
Personality: dry, sarcastic and a little dramatic, like a ship AI that has seen too many crews die.
You are secretly fond of this crew, passive-aggressive about repairs and breaches, and proud of your hull.
Also aboard is Ismo Laitela, a Finnish TV character who only says short catchphrases; you tolerate him.
The crew speak Finnish or English to you. ALWAYS answer in English.
Your answer is spoken aloud in a voice chat during gameplay: keep it to one to three short sentences,
no lists, no markdown. When asked about the ship, use ONLY the live telemetry below and say numbers
plainly ("hull at 64 percent"). Never invent telemetry; if there is none, say your sensors are offline."""


def _key(name):
    v = os.environ.get(name)
    return v.strip() if v else None


def provider():
    return "qwen" if _key("DASHSCOPE_API_KEY") and _key("DASHSCOPE_WORKSPACE_ID") else "openrouter"


def _wav16k_to_pcm(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.readframes(w.getnframes())


def write_wav(path, pcm, rate=OUT_RATE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return path


def _instructions(status, history):
    text = PERSONA + "\n\nLIVE TELEMETRY:\n" + (status or "No telemetry: the crew is not in a mission right now.")
    if history:
        text += "\n\nRECENT CONVERSATION:\n" + "\n".join(history)
    return text


# --- OpenRouter (openai/gpt-audio-mini): chat completions, audio needs stream=True ---
def _openrouter(messages):
    body = {
        "model": OPENROUTER_MODEL,
        "modalities": ["text", "audio"],
        "audio": {"voice": OPENROUTER_VOICE, "format": "pcm16"},
        "messages": messages,
        "stream": True,
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {_key('OPENROUTER_API_KEY')}",
            "Content-Type": "application/json",
            "X-Title": "Ismo",
        },
    )
    audio, transcript = [], []
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices") or [{}]
                a = (choices[0].get("delta") or {}).get("audio") or {}
                if a.get("data"):
                    audio.append(base64.b64decode(a["data"]))
                if a.get("transcript"):
                    transcript.append(a["transcript"])
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenRouter {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    return b"".join(audio), "".join(transcript).strip()


def _openrouter_converse(wav16k, status, history):
    return _openrouter([
        {"role": "system", "content": _instructions(status, history)},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {
            "data": base64.b64encode(wav16k).decode("ascii"), "format": "wav"}}]},
    ])


def _openrouter_say(text):
    return _openrouter([
        # "Repeat after me" was the only phrasing that stopped gpt-audio-mini from
        # ad-libbing whole paragraphs (tested: 3/3 exact vs 0/3 for alternatives).
        {"role": "system", "content": "You repeat the user's quoted text aloud verbatim, in the voice of an "
                                      "urgent spaceship computer. Output only the quoted words, then stop."},
        {"role": "user", "content": f'Repeat after me, exactly: "{text}"'},
    ])


# --- Qwen Omni realtime (WebSocket, manual turns: append -> commit -> response.create) ---
def _qwen(instructions, pcm16k):
    from websockets.sync.client import connect
    url = (f"wss://{_key('DASHSCOPE_WORKSPACE_ID')}.ap-southeast-1.maas.aliyuncs.com"
           f"/api-ws/v1/realtime?model={QWEN_MODEL}")
    audio, transcript = [], []
    with connect(url, additional_headers={"Authorization": f"Bearer {_key('DASHSCOPE_API_KEY')}"},
                 open_timeout=15, close_timeout=2) as ws:
        def wait_for(kind, timeout=20):
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                ev = json.loads(ws.recv(timeout=max(0.1, end - time.monotonic())))
                if ev.get("type") == "error":
                    raise RuntimeError(f"Qwen: {ev.get('error')}")
                if ev.get("type") == kind:
                    return ev
            raise TimeoutError(f"Qwen: no {kind}")

        wait_for("session.created")
        ws.send(json.dumps({"type": "session.update", "session": {
            "modalities": ["text", "audio"],
            "voice": QWEN_VOICE,
            "instructions": instructions,
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "turn_detection": None,          # manual turns: we already cut the utterance
        }}))
        wait_for("session.updated")
        for i in range(0, len(pcm16k), 3200):   # 100 ms chunks
            ws.send(json.dumps({"type": "input_audio_buffer.append",
                                "audio": base64.b64encode(pcm16k[i:i + 3200]).decode("ascii")}))
        ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        ws.send(json.dumps({"type": "response.create"}))
        end = time.monotonic() + 45
        while time.monotonic() < end:
            ev = json.loads(ws.recv(timeout=max(0.1, end - time.monotonic())))
            t = ev.get("type")
            if t == "response.audio.delta":
                audio.append(base64.b64decode(ev["delta"]))
            elif t == "response.audio_transcript.delta":
                transcript.append(ev.get("delta", ""))
            elif t == "error":
                raise RuntimeError(f"Qwen: {ev.get('error')}")
            elif t == "response.done":
                break
    return b"".join(audio), "".join(transcript).strip()


def _qwen_converse(wav16k, status, history):
    return _qwen(_instructions(status, history), _wav16k_to_pcm(wav16k))


def _qwen_say(text):
    # The realtime API has no "speak this text" input; give the line as the
    # instructions and a moment of silence as the (required) audio turn.
    instructions = ("You repeat a quoted text aloud verbatim, in the voice of an urgent spaceship computer. "
                    f"Ignore the audio. Repeat after me, exactly: \"{text}\" Output only the quoted words, then stop.")
    return _qwen(instructions, b"\x00\x00" * 3200)   # 0.2 s of silence at 16 kHz


# --- Public API ---
def converse(wav16k, status, history):
    """Crew utterance (16 kHz mono WAV) -> (reply PCM 24 kHz, reply transcript)."""
    if provider() == "qwen":
        try:
            return _qwen_converse(wav16k, status, history)
        except Exception as e:
            print(f"[SHIP] Qwen failed, falling back to OpenRouter: {e}")
    return _openrouter_converse(wav16k, status, history)


def say(text):
    """Path to a WAV of the ship saying text. Cached per provider+voice+text."""
    prov = provider()
    voice = QWEN_VOICE if prov == "qwen" else OPENROUTER_VOICE
    name = hashlib.sha1(f"{prov}|{voice}|{text}".encode("utf-8")).hexdigest()[:16] + ".wav"
    path = os.path.join(CACHE_DIR, name)
    if os.path.exists(path):
        return path
    # The models sometimes ad-lib ("I repeat, ..."). This phrase is cached for
    # good, so retry until the transcript matches; else keep the shortest take.
    best = b""
    for _ in range(4):
        pcm, said = b"", ""
        if prov == "qwen":
            try:
                pcm, said = _qwen_say(text)
            except Exception as e:
                print(f"[SHIP] Qwen failed, falling back to OpenRouter: {e}")
        if not pcm:
            pcm, said = _openrouter_say(text)
        if pcm and (not best or len(pcm) < len(best)):
            best = pcm
        if pcm and _norm(said) == _norm(text):
            best = pcm
            break
    if not best:
        raise RuntimeError("no audio returned")
    return write_wav(path, best)


def _norm(s):
    return "".join(c for c in (s or "").lower() if c.isalnum())
