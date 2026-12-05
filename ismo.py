import os
import io
import re
import sys
import time
import json
import wave
import base64
import signal
import queue
import random
import shutil
import tempfile
import collections
import threading
import asyncio
import urllib.request
import urllib.error
import numpy as np
import discord
from dotenv import load_dotenv

load_dotenv()
import game_input   # voice movement ("Ismo, liiku eteenpäin"); reads env, so after load_dotenv
import agent        # Void Crew AI agent: telemetry, demo recording, walking to posts

# Where the agent runs. Empty = inside this bot (same PC as the game). Set it to
# e.g. http://192.168.1.20:8766 when the agent plays on another PC.
AGENT_URL = os.environ.get("AGENT_URL", "").strip()
GOTO_PENDING_S = 5.0          # "mene vasempaan" ... how long to wait for "tykkiin"
goto_pending_text, goto_pending_until = "", 0.0


# Ismo answers an order with one of these: okay lines when the agent took it,
# refusal lines when it couldn't (game not in front, no such post, no route...).
ORDER_OK_LINES = ["asia_on_selvä", "ilman_muuta", "joo_ilman_muuta", "kyllä_totta_kai", "no_totta_kai",
                  "tottakai", "selvä", "anna_mennä_vaan", "no_siitä_siitä", "täältä_tullaan", "tullaan",
                  "viitta_päälle_ja_menoks", "nyt_me_tehdään_näin", "totta_kai_niinpä_tietysti"]
ORDER_FAIL_LINES = ["ei_se_käy", "en_tiedä", "no_eihän_tästä_mitään_tule", "ei_mulla_oo__tässä_osaa_eikä_arpaa",
                    "mitä_ihmettä", "ai_hitto"]
ORDER_FAIL_PREFIXES = ("ohitettu", "ei ", "virhe", "jo siellä")
ACK_KINDS = ("goto", "move", "turn", "jump", "record_start", "record_stop")
_last_ack = None


def say_ack(ok, lines=None):
    """Plays a short confirmation (or refusal) line; over a song if one is playing."""
    global _last_ack
    pool = [l for l in (lines or (ORDER_OK_LINES if ok else ORDER_FAIL_LINES))
            if l != _last_ack and os.path.exists(f"{ISMO.folder}/{l}.wav")]
    if not pool or not current_voice_client:
        return
    _last_ack = random.choice(pool)
    path = f"{ISMO.folder}/{_last_ack}.wav"
    conversation.append(f"Ismo: {_last_ack.replace('_', ' ')}")
    if bot.loop and bot.loop.is_running():
        bot.loop.call_soon_threadsafe(lambda: play_over_song([path]) if song_playing else queue_audio(path))


def agent_command(cmd):
    """Sends a parsed movement/navigation command to the agent, logs the result,
    and has Ismo confirm (or refuse) the order out loud."""
    def run():
        try:
            if AGENT_URL:
                result = agent.send_command(AGENT_URL, cmd)
            else:
                result = agent.handle_command(cmd)
        except Exception as e:
            result = f"virhe: {e}"
        print(f"[MOVE] {cmd['kind']}: {result}")
        if cmd["kind"] in ACK_KINDS:
            if str(result).startswith("jo siellä"):
                say_ack(True, ["no_täällähän_minä"])      # already sitting there
            else:
                say_ack(not str(result).startswith(ORDER_FAIL_PREFIXES))
    threading.Thread(target=run, daemon=True).start()

# --- DEBUG: keep py-cord's gateway/voice warnings+errors in a file. Voice now
# works, so this is at WARNING level (set to DEBUG to trace a voice handshake). ---
import logging
_discord_log = logging.getLogger("discord")
_discord_log.setLevel(logging.WARNING)
_vh = logging.FileHandler("discord_debug.log", mode="w", encoding="utf-8")
_vh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
_discord_log.addHandler(_vh)

# --- 1. SETUP & CONFIG ---
# Fix for Python 3.14+ (asyncio.get_event_loop() no longer auto-creates a loop)
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# Use Pycord's Bot (supports voice receiving)
intents = discord.Intents.default()
intents.voice_states = True
intents.guilds = True
bot = discord.Bot(intents=intents)
print(f"[DEBUG] Using py-cord version: {discord.__version__}")
BOT_TOKEN = os.environ.get("DISCORD_TOKEN")

# Global State
current_voice_client = None
playback_queue = queue.Queue()
transcription_queue = queue.Queue()   # carries final transcript strings

listening = False   # True while in voice; the sink drops audio otherwise

# --- 2. CLIENTS ---
# OpenRouter Decisions API (Jev by TypeSafe). This model
# doesn't generate text: it scores a fixed list of options, so we hand it the
# voice lines as options and play the most probable one(s).
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    sys.exit("OPENROUTER_API_KEY not set (add it to .env or the environment).")
# "~typesafe/jev-latest" always points at the newest Jev release.
DECISION_MODEL = os.environ.get("DECISION_MODEL", "~typesafe/jev-latest")
DECISION_URL = "https://openrouter.ai/api/alpha/decisions"
DECISION_MAX_LINES = 2        # play at most this many lines per reply
DECISION_MAX_OPTIONS = 255    # API limit per choice question; more lines -> random subset
DECISION_EXTRA_MIN_P = 0.25   # a 2nd line must be at least this probable

# Speech-to-text, also through OpenRouter. Synchronous: the sink cuts
# utterances itself (see StreamSink) and sends each one as a WAV clip.
TRANSCRIBE_MODEL = os.environ.get("TRANSCRIBE_MODEL", "openai/gpt-transcribe")
TRANSCRIBE_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
TRANSCRIBE_LANGUAGE = "fi"
TRANSCRIBE_PROMPT = "Keskustelu Ismo Laitelan ja Seppo Taalasmaan kanssa."   # biases toward the names
ENDPOINT_S = 0.8      # this long without packets from a user = they stopped talking
                      # (may cut sentences at breathing pauses; 1.5 avoided that but felt slow)
MIN_SPEECH_S = 0.3    # shorter clips are noise, not worth transcribing
MAX_SPEECH_S = 30     # flush long monologues without waiting for a pause

# "soita ..." -> a smarter chat model works out which song the user means,
# yt-dlp finds it on YouTube and the bot streams the audio into voice.
SONG_MODEL = os.environ.get("SONG_MODEL", "openai/gpt-6-luna")
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
SONG_TRIGGER = re.compile(r"\b(?:soita|soitas|soitappa|soittakaa|play|laita soimaan)\b\s+(.+)")
SONG_BARE_TRIGGER = re.compile(r"\b(?:soita|soitas|soitappa|soittakaa|play|laita soimaan)\s*$")
SOITA_WAIT_S = 6.0        # after a bare "soita", the next utterance is the song request
soita_wait_until = 0.0
# Stop a song that's playing. Not "lopeta": it comes up in normal talk
# ("lopeta ohjuksesta") and cut songs off by accident.
SONG_STOP_WORDS = ("stop", "stoppi", "stoppaa", "seis", "hiljaa")
# Output cap per agent call. OpenRouter reserves each in-flight request's
# worst-case cost against the balance; uncapped GPT-6 calls reserved so much
# that transcriptions running at the same time got 402 (in_flight_budget_exhausted).
SONG_AGENT_MAX_TOKENS = 8000
SONG_AGENT_MAX_STEPS = 6  # model turns before we take the best hit found so far

# --- Characters ---
# Each character has a folder of voice lines and a persona. The decision model
# gets the persona as instructions and the lines as choice options keyed
# "l<number>". Lines named only with digits (000.wav etc.) carry no meaning,
# so they aren't offered.
class Character:
    def __init__(self, name, genitive, folder, prompt_file, wake_words):
        self.name = name
        self.genitive = genitive          # "Ismon", "Sepon" (for the question text)
        self.folder = folder
        self.wake_words = wake_words      # transcript substrings that address him
        with open(prompt_file, "r", encoding="utf-8") as f:
            # Only the persona part; the old number-answer rules don't apply.
            self.persona = f.read().split("Vastausohjeet:")[0].strip()
        self.lines = [f[:-4] for f in os.listdir(folder) if f.endswith(".wav")]
        self.options = {
            f"l{i+1}": line.replace("_", " ").strip("! ")
            for i, line in enumerate(self.lines)
            if not line.isdigit()
        }
        # Lines said recently aren't offered again for a while, so endless
        # banter doesn't loop on the same few clips (Seppo only has a dozen).
        self.recent = collections.deque(maxlen=4)

ISMO = Character("Ismo", "Ismon", "voice_lines", "prompt.txt",
                 ["ismo", "isma", "ismoo", "ismaa", "osmo", "osmoo"])
SEPPO = Character("Seppo", "Sepon", "seppo_lines", "seppo_prompt.txt",
                  ["seppo", "sepo", "seppoo", "sepoo"])

# Shared by both characters, so each one hears what the other said:
# recent "Käyttäjä: ..." / "Ismo: ..." / "Seppo: ..." lines.
conversation = []

# Greeting voice lines (played randomly when joining)
GREETING_FILES = [
    "voice_lines/miten_voin_palvella.wav",
    "voice_lines/täältä_tullaan.wav",
    "voice_lines/tadaa.wav",
    "voice_lines/täällä_tehdään_työt_niin_kun_mä_haluan.wav",
    "voice_lines/terve.wav",
    "voice_lines/toivottavasti_en_ammu_kaksijalkasta.wav",
    "voice_lines/uh.wav",
    "voice_lines/viitta_päälle_ja_menoks.wav",
    "voice_lines/wow.wav",
    "voice_lines/lallallaa.wav",
    "voice_lines/katos_katos.wav"
]

# --- 3. AUDIO SINK (buffers each speaker, cuts utterances at pauses) ---
# Requires py-cord with the DAVE voice-receive fix (PR #3159, 2.8.1.dev+ /
# 2.9.0). That build's Sink base provides is_opus() (defaults False -> decoded
# PCM), walk_children(), __sink_listeners__ and init(vc), and decrypts DAVE
# before Opus-decoding, so received audio is clean. We only override write().
class StreamSink(discord.sinks.Sink):
    """Collects each speaker's PCM and transcribes it once they pause.

    Discord only sends packets while someone is talking, so a gap of
    ENDPOINT_S with no packets from a user means their utterance is over.
    Buffers are per user, so people talking over each other don't get mixed.
    """

    def __init__(self):
        super().__init__()
        self._buffers = {}   # user id -> [bytearray of 48 kHz mono PCM, last packet time]
        self._lock = threading.Lock()
        self._stopped = False
        threading.Thread(target=self._watch, daemon=True).start()

    def write(self, data, user):
        # py-cord delivers a VoiceData (PCM in .pcm); older builds passed bytes.
        if hasattr(data, "pcm"):
            data = data.pcm
        if not data or not listening:
            return

        # Discord PCM is 48 kHz 16-bit stereo; downmix to mono.
        try:
            mono = (
                np.frombuffer(data, dtype=np.int16)
                .reshape(-1, 2)
                .mean(axis=1)
                .astype(np.int16)
                .tobytes()
            )
        except ValueError:
            mono = data  # odd length / already mono — use as-is

        key = getattr(user, "id", user)
        with self._lock:
            buf = self._buffers.setdefault(key, [bytearray(), 0.0])
            buf[0].extend(mono)
            buf[1] = time.monotonic()
            # Someone monologuing: don't wait for a pause forever.
            if len(buf[0]) >= MAX_SPEECH_S * 48000 * 2:
                self._flush(key)

    def _watch(self):
        """Every 100 ms, flush buffers whose speaker has gone quiet."""
        while not self._stopped:
            time.sleep(0.1)
            now = time.monotonic()
            with self._lock:
                for key in [k for k, (_, last) in self._buffers.items() if now - last >= ENDPOINT_S]:
                    self._flush(key)

    def _flush(self, key):
        """Hand a finished utterance to a transcription thread (lock held)."""
        pcm = bytes(self._buffers.pop(key)[0])
        if len(pcm) < MIN_SPEECH_S * 48000 * 2:
            return  # a click or cough, not speech
        threading.Thread(target=transcribe_and_queue, args=(pcm,), daemon=True).start()

    def cleanup(self):
        self._stopped = True


# --- 3b. DAVE WATCHDOG ---
# The py-cord DAVE receive build silently drops packets it can't decrypt
# (debug-level log at most) and the Opus decoder turns them into filler
# audio, so the bot "hears" only blanks. This happens e.g. after Discord
# rotates the DAVE keys when someone joins or leaves the channel. We count
# decrypt results and rejoin the channel if nothing has decrypted for a while.
from discord.voice.receive.reader import PacketDecryptor

decrypt_stats = {"ok": 0, "fail": 0}
_orig_decrypt_rtp = PacketDecryptor.decrypt_rtp

def _counting_decrypt_rtp(self, packet):
    data = _orig_decrypt_rtp(self, packet)
    dave = self.client._connection.dave_session
    if dave is not None and dave.ready:
        decrypt_stats["ok" if data else "fail"] += 1
    return data

PacketDecryptor.decrypt_rtp = _counting_decrypt_rtp

WATCHDOG_WINDOW_S = 2.0
WATCHDOG_BAD_WINDOWS = 3      # ~6 s of only undecryptable audio -> rejoin
WATCHDOG_COOLDOWN_S = 30      # don't rejoin more often than this

def dave_watchdog():
    """Every couple of seconds, check whether incoming audio still decrypts."""
    bad_windows, last_rejoin = 0, 0.0
    while True:
        time.sleep(WATCHDOG_WINDOW_S)
        ok, fail = decrypt_stats["ok"], decrypt_stats["fail"]
        decrypt_stats["ok"] = decrypt_stats["fail"] = 0
        if fail:
            print(f"[DEBUG] DAVE: {fail} packets undecryptable, {ok} ok in last {WATCHDOG_WINDOW_S:.0f}s")
        if ok == 0 and fail >= 25:
            bad_windows += 1
        elif ok or fail:
            bad_windows = 0
        if (bad_windows >= WATCHDOG_BAD_WINDOWS and listening
                and time.monotonic() - last_rejoin > WATCHDOG_COOLDOWN_S
                and bot.loop and bot.loop.is_running()):
            print("[DEBUG] Audio can't be decrypted anymore — rejoining voice")
            bad_windows, last_rejoin = 0, time.monotonic()
            asyncio.run_coroutine_threadsafe(rejoin_voice(), bot.loop)


# --- 4. TRANSCRIPTION (OpenRouter speech-to-text) ---
# OpenRouter reserves each in-flight request's worst-case cost against the
# credit balance; with a low balance, many parallel transcriptions get 402
# (in_flight_budget_exhausted). So run only a couple at once and retry 402s.
_transcribe_slots = threading.Semaphore(6)
TRANSCRIBE_RETRIES = 3

def transcribe_and_queue(pcm48):
    """Transcribes one utterance and pushes the text to transcription_queue."""
    text = None
    with _transcribe_slots:
        for attempt in range(TRANSCRIBE_RETRIES + 1):
            try:
                text = transcribe(pcm48)
                break
            except Exception as e:
                if "OpenRouter 402" in str(e) and attempt < TRANSCRIBE_RETRIES:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                print(f"Transcription Error: {str(e)[:160]}")
                return
    if text:
        # The audio travels along: the ship computer listens to the real voice.
        transcription_queue.put((text, pcm48))
    else:
        print(f"[DEBUG] {len(pcm48) / 96000:.1f}s of audio transcribed as nothing")

def pcm48_to_wav16k(pcm48):
    """48 kHz mono 16-bit PCM -> 16 kHz mono WAV bytes (average every 3 samples)."""
    samples = np.frombuffer(pcm48, dtype=np.int16)
    samples = samples[: len(samples) // 3 * 3].reshape(-1, 3).mean(axis=1).astype(np.int16)
    wav = io.BytesIO()
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.tobytes())
    return wav.getvalue()

def transcribe(pcm48):
    """48 kHz mono 16-bit PCM -> text, via OpenRouter's transcription API."""
    body = {
        "model": TRANSCRIBE_MODEL,
        "input_audio": {"data": base64.b64encode(pcm48_to_wav16k(pcm48)).decode("ascii"), "format": "wav"},
        "language": TRANSCRIBE_LANGUAGE,
        "prompt": TRANSCRIBE_PROMPT,
    }
    req = urllib.request.Request(
        TRANSCRIBE_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "X-Title": "Ismo",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return (json.load(r).get("text") or "").strip()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenRouter {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")


# --- 5. TRANSCRIPT DISPATCH ---
# Default to "hiljaa" (quiet) mode: Ismo only responds when addressed by name.
# Say "puhutaan" to switch to active mode (responds to everything).
# The bot never self-mutes: muting made its replies inaudible and
# change_voice_state() mid-session can disrupt voice receive.
ismoTalking = False

def process_audio():
    """Reads final transcripts and dispatches them to the LLM."""
    print("[DEBUG] Transcript worker started, waiting for transcripts...")
    while True:
        item = transcription_queue.get()
        full_text, pcm = item if isinstance(item, tuple) else (item, None)
        try:
            handle_transcript(full_text, pcm)
        except Exception as e:
            import traceback
            print(f"Error in processing: {e}")
            traceback.print_exc()

def handle_transcript(full_text, pcm=None):
    """Applies hiljaa/puhutaan/name gating, then lets the addressed characters answer.

    Seppo answers only when named. Ismo answers when named, and in puhutaan
    mode also to everything that isn't addressed to Seppo alone. If both are
    named, they answer in the order they were mentioned.
    """
    global ismoTalking
    full_text = (full_text or "").strip()
    if not full_text:
        return

    print(f"User: {full_text}")
    # Remove punctuation for wake-word / command detection
    text_clean = re.sub(r'[^\w\s]', '', full_text.lower())

    def mention_pos(char):
        hits = [text_clean.find(w) for w in char.wake_words if w in text_clean]
        return min(hits) if hits else None

    ismo_at, seppo_at = mention_pos(ISMO), mention_pos(SEPPO)
    ismo_answers = ismo_at is not None

    # --- Movement: "Ismo, liiku eteenpäin" -> presses keys in the game window ---
    # "seis"/"pysähdy" stops a move even without the name (and still falls
    # through, so it also stops a song).
    # "Ismo, mene ruoriin" walks to a post; "aloita/lopeta nauhoitus" records demo walks.
    global goto_pending_text, goto_pending_until
    move = game_input.parse(text_clean)
    if not move and time.monotonic() < goto_pending_until:
        # Second half of a command cut by a pause: "Ismo, mene vasempaan" + "tykkiin".
        move = game_input.parse(goto_pending_text + " " + text_clean)
        if move and move["kind"] == "goto":
            ismo_at = 0   # the first half named him
        else:
            move = None
    goto_pending_until = 0.0
    if move and move["kind"] == "goto_pending":
        if ismo_at is not None:
            goto_pending_text, goto_pending_until = text_clean, time.monotonic() + GOTO_PENDING_S
            print("[MOVE] Waiting for the post name...")
            conversation.append(f"Käyttäjä: {full_text}")
            return
        move = None
    if move and move["kind"] == "stop":
        if game_input.moving() or (not AGENT_URL and agent.navigator.busy()):
            agent_command(move)
        elif AGENT_URL:
            agent_command(move)     # remote agent: can't see if it's busy, just send
    elif move and ismo_at is not None:
        agent_command(move)
        conversation.append(f"Käyttäjä: {full_text}")
        return

    # --- Ship computer: "Computer, ..." -> the ship AI answers in its own voice ---
    if pcm is not None and SHIP_WAKE.search(text_clean):
        conversation.append(f"Käyttäjä: {full_text}")
        threading.Thread(target=ship_converse, args=(full_text, pcm), daemon=True).start()
        return

    # --- Music: "soita <song>" plays it from YouTube; "seis"/"lopeta"/"hiljaa" stops it ---
    global soita_wait_until
    song_request_text = None
    if SONG_TRIGGER.search(text_clean):
        song_request_text = full_text
    elif SONG_BARE_TRIGGER.search(text_clean):
        # "Soita." with the song cut into the next utterance by a pause.
        soita_wait_until = time.monotonic() + SOITA_WAIT_S
        conversation.append(f"Käyttäjä: {full_text}")
        print("[DEBUG] Heard bare 'soita', waiting for the song name")
        return
    elif time.monotonic() < soita_wait_until and not any(w in text_clean.split() for w in SONG_STOP_WORDS):
        song_request_text = f"Soita {full_text}"
    if song_request_text:
        soita_wait_until = 0.0
        conversation.append(f"Käyttäjä: {full_text}")
        # Own thread: the agent takes a while and "hiljaa"/"seis" must still get through.
        threading.Thread(target=play_song_request, args=(song_request_text,), daemon=True).start()
        return
    if (song_playing or song_pending) and any(w in text_clean.split() for w in SONG_STOP_WORDS):
        stop_song()
        if "hiljaa" not in text_clean:
            return

    # --- Banter mode: "Ismo ja Seppo" -> they talk to each other until "hiljaa" ---
    if "hiljaa" in text_clean and banter_on:
        stop_banter()
    elif BANTER_TRIGGER.search(text_clean):
        start_banter(first=ISMO if (seppo_at is None or (ismo_at is not None and ismo_at < seppo_at)) else SEPPO)
        conversation.append(f"Käyttäjä: {full_text}")
        return
    elif banter_on:
        # The next turn answers this; naming one of them makes him go next.
        global banter_next
        conversation.append(f"Käyttäjä: {full_text}")
        if ismo_at is not None and (seppo_at is None or ismo_at < seppo_at):
            banter_next = ISMO
        elif seppo_at is not None:
            banter_next = SEPPO
        return

    if "hiljaa" in text_clean:
        # Go quiet right away: no reply line, cut whatever is playing, and
        # answer only when named again. Keeps listening the whole time.
        ismoTalking = False
        print("[DEBUG] Ismo going quiet")
        cut_audio()
        conversation.append(f"Käyttäjä: {full_text}")
        return
    elif "puhutaan" in text_clean:
        ismoTalking = True
        ismo_answers = True
        print("[DEBUG] Ismo resuming conversation")
    elif ismoTalking and seppo_at is None:
        ismo_answers = True

    speakers = []
    if ismo_answers:
        speakers.append((ismo_at if ismo_at is not None else -1, ISMO))
    if seppo_at is not None:
        speakers.append((seppo_at, SEPPO))
    if not speakers:
        print("[DEBUG] Nobody mentioned, ignoring")
        return

    conversation.append(f"Käyttäjä: {full_text}")
    for _, char in sorted(speakers, key=lambda s: s[0]):
        respond(char)

# --- 5b. BANTER MODE ---
BANTER_TRIGGER = re.compile(r"\b(ismo|isma|osmo)\w* ja (seppo|sepo)\w*|\b(seppo|sepo)\w* ja (ismo|isma|osmo)\w*")
BANTER_PAUSE_S = (0.4, 1.2)   # random gap between turns, so it sounds less robotic
banter_on = False
banter_next = None            # Character who speaks next (None = whoever didn't speak last)
banter_wake = threading.Event()

def start_banter(first):
    global banter_on, banter_next
    print(f"[DEBUG] Banter mode ON ({first.name} starts)")
    banter_on, banter_next = True, first
    banter_wake.set()

def stop_banter():
    """Ends banter and cuts off whatever they were saying."""
    global banter_on, banter_next
    print("[DEBUG] Banter mode OFF")
    banter_on, banter_next = False, None
    cut_audio()

def cut_audio():
    """Drops queued voice lines and stops whatever is playing."""
    while not playback_queue.empty():
        try:
            playback_queue.get_nowait()
        except queue.Empty:
            break
    vc = current_voice_client
    if vc and vc.is_playing() and bot.loop and bot.loop.is_running():
        bot.loop.call_soon_threadsafe(stop_playback, vc)

def stop_playback(vc):
    """Stops only the audio being played.

    Don't use vc.stop(): in this py-cord build it also stops the voice
    reader, so the bot silently stops hearing anyone (recording ends).
    This is the playback half of VoiceClient.stop().
    """
    if vc._player:
        vc._player.stop()   # its after-callback still fires and calls play_next()
    if vc._player_future:
        vc.loop.call_soon_threadsafe(vc._set_future_result_if_pending, vc._player_future, None)
    vc._player = None
    vc._player_future = None

def audio_idle():
    vc = current_voice_client
    return playback_queue.empty() and not (vc and vc.is_playing())

def banter_loop():
    """While banter is on: wait for the last line to finish, then let the other one answer."""
    global banter_next
    last = None
    while True:
        banter_wake.wait()
        if not banter_on:
            banter_wake.clear()
            continue
        # Wait until we're in voice and nothing is playing.
        while banter_on and not (listening and audio_idle()):
            time.sleep(0.1)
        time.sleep(random.uniform(*BANTER_PAUSE_S))
        if not banter_on or not audio_idle():
            continue
        char = banter_next or (SEPPO if last is ISMO else ISMO)
        banter_next = None
        respond(char)
        last = char
        time.sleep(0.3)  # let the queued clip start before checking idle again

def respond(char, question=None, max_lines=DECISION_MAX_LINES):
    """Picks voice lines for the character and queues them for playback.

    question overrides what the decision model is asked (default: the best
    reply to the latest message).
    """
    try:
        indexes = pick_lines_decision(char, question, max_lines)
    except Exception as e:
        print(f"LLM Error ({char.name}): {e}")
        return

    for index in indexes:
        if 0 <= index < len(char.lines):
            # Queue audio safely from this thread
            file_path = f"{char.folder}/{char.lines[index]}.wav"
            try:
                if bot.loop and bot.loop.is_running():
                    bot.loop.call_soon_threadsafe(queue_audio, file_path)
            except RuntimeError:
                print("[DEBUG] Event loop closed, skipping audio playback")

def _decide(state, questions):
    """POSTs to the OpenRouter Decisions API and returns its answers dict."""
    body = {"model": DECISION_MODEL, "state": state, "questions": questions}
    req = urllib.request.Request(
        DECISION_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "X-Title": "Ismo",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.load(r)["answers"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenRouter {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")

def _ranked(answer):
    """(option, probability) pairs of a choice answer, most probable first."""
    probs = answer.get("probabilities") or {}
    if isinstance(probs, list):  # tolerate [{option, probability}] shape
        probs = {p.get("option") or p.get("label"): p.get("probability", 0) for p in probs}
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    return ranked or [(answer["choice"], 1.0)]

def pick_lines_decision(char, question=None, max_lines=DECISION_MAX_LINES):
    """Asks the decision model (OpenRouter Decisions API) which of the
    character's lines best answers the latest message in the conversation.

    A choice question takes at most 255 options. To keep it to one call, a
    character with more lines gets a random 255 of them each time (special
    "!...!" lines are always included). Returns 0-based char.lines indexes:
    the winner, plus a runner-up if it's also likely.
    """
    del conversation[:-8]
    state = "\n".join(conversation)
    instructions = f"{char.persona}\n\n" + (question or (
        f"Mikä {char.genitive} repliikki sopii parhaiten "
        "vastaukseksi keskustelun viimeiseen viestiin?"
    ))
    options = char.options

    keys = [k for k in options if k not in char.recent]
    if len(keys) > DECISION_MAX_OPTIONS:
        pinned = [k for k in keys if char.lines[int(k[1:]) - 1].startswith("!")]
        rest = [k for k in keys if k not in pinned]
        keys = pinned + random.sample(rest, DECISION_MAX_OPTIONS - len(pinned))

    final = _decide(state, {"reply": {
        "type": "choice",
        "instructions": instructions,
        "criteria": {k: options[k] for k in keys},
    }})["reply"]
    ranked = _ranked(final)
    picks = [k for k, p in ranked[:max_lines]
             if k == ranked[0][0] or p >= DECISION_EXTRA_MIN_P]

    char.recent.extend(picks)
    said = [options[k] for k in picks]
    print(f"{char.name}: {said} (p={[round(p, 2) for k, p in ranked[:len(picks)]]})")
    conversation.append(f"{char.name}: {' '.join(said)}")
    return [int(k[1:]) - 1 for k in picks]

# --- 6. AUDIO PLAYBACK ---
# Queue items are voice-line paths (str) or songs: ("song", path, title).
SONG_VOLUME = 0.5     # YouTube audio is much louder than the voice lines
song_playing = False
_play_lock = threading.Lock()

def queue_audio(file_path):
    """Adds file to queue and starts playback if idle."""
    if not os.path.exists(file_path):
        print(f"Missing file: {file_path}")
        return

    playback_queue.put(file_path)
    if current_voice_client and not current_voice_client.is_playing():
        play_next()

def play_next():
    """Plays the next item in the queue (called from the loop and from after-callbacks)."""
    global song_playing
    with _play_lock:
        vc = current_voice_client
        if not vc or vc.is_playing():
            return
        if playback_queue.empty():
            song_playing = False
            return
        global current_song
        item = playback_queue.get()
        if isinstance(item, tuple):
            # ("song", path, title[, start offset in seconds])
            _, path, title, *rest = item
            offset = rest[0] if rest else 0.0
            print(f"Playing song: {title}" + (f" (from {offset:.0f}s)" if offset else ""))
            before = f"-ss {offset:.2f}" if offset else None
            source = SongSource(discord.FFmpegPCMAudio(path, before_options=before, options="-vn"),
                                volume=SONG_VOLUME)
            current_song = {"path": path, "title": title, "offset": offset, "source": source}
            song_playing = True
        else:
            print(f"Playing: {item}")
            source = discord.FFmpegPCMAudio(item)
            current_song = None
            song_playing = False

        def after(e):
            if e:
                print(f"[DEBUG] Playback error: {e}")
            play_next()

        try:
            vc.play(source, after=after)
        except Exception as e:
            print(f"[DEBUG] play() failed: {e}")

class SongSource(discord.PCMVolumeTransformer):
    """Volume-adjusted song that counts its 20 ms frames, so we know where it is."""
    def __init__(self, original, volume=1.0):
        super().__init__(original, volume=volume)
        self.frames = 0

    def read(self):
        data = super().read()
        if data:
            self.frames += 1
        return data

current_song = None   # {"path", "title", "offset", "source"} while a song plays

def song_position():
    """Seconds into the current song (None if no song is playing)."""
    s = current_song
    if not (s and song_playing):
        return None
    return s["offset"] + s["source"].frames * 0.02

def play_over_song(items):
    """Event loop: play items now; a song that was playing resumes afterwards
    from where it was cut (used by the ship computer)."""
    pos = song_position()
    if pos is not None:
        items = list(items) + [("song", current_song["path"], current_song["title"], pos)]
    play_now(items)

def play_now(items):
    """Event loop: drop the queue, cut what's playing, and play items in order."""
    vc = current_voice_client
    if not (vc and vc.is_connected()):
        print("[DEBUG] Not in voice, can't play")
        return
    while not playback_queue.empty():
        try:
            playback_queue.get_nowait()
        except queue.Empty:
            break
    for item in items:
        playback_queue.put(item)
    if vc.is_playing():
        stop_playback(vc)   # its after-callback, or the call below, starts the first item
    play_next()

# --- 6b. MUSIC ("soita ...") ---
# A small agent loop: SONG_MODEL gets search_youtube and play tools, searches
# as many times as it likes (up to SONG_AGENT_MAX_STEPS turns) and picks the
# video that best fits what the user most likely wants.
CONFIRM_QUESTION = (
    "Käyttäjä pyysi juuri soittamaan musiikkia. Mikä Ismon repliikki sopii "
    "parhaiten kuittaukseksi, että hän laittaa biisin soimaan?"
)
COMMENT_QUESTION = (
    "Ismo laittoi juuri soimaan kappaleen \"{title}\". Mikä Ismon repliikki sopii "
    "parhaiten kommentiksi juuri tästä kappaleesta sen alkaessa?"
)
SONG_DIR = os.path.join(tempfile.gettempdir(), "ismo_songs")
song_request = 0      # bumps per request/stop, so a stale agent result is dropped
song_pending = False  # an agent is still working on a request
song_history = []     # titles played this session, for the agent's sense of taste

def play_song_request(request_text, auto=False):
    """Own thread: confirm, run the agent, download, then comment + play.

    auto=True is the auto-DJ (nobody asked), so Ismo skips the "okay!" line
    and only comments when the song starts.
    """
    global song_request, song_pending
    song_request += 1
    my_req = song_request
    song_pending = True
    try:
        confirm = None if auto else line_path(ISMO, CONFIRM_QUESTION)
        if confirm and bot.loop and bot.loop.is_running():
            bot.loop.call_soon_threadsafe(play_now, [confirm])

        video_id, why = song_agent(request_text)
        path, title = download_audio(video_id)
        if my_req != song_request:
            print(f"[DEBUG] Song '{title}' no longer wanted, dropping")
            return
        print(f"[DEBUG] Song: '{title}' — {why}")
        song_history.append(title)
        del song_history[:-10]
        conversation.append(f"Ismo: (laittaa soimaan: {title})")
        comment = line_path(ISMO, COMMENT_QUESTION.format(title=title))
        if my_req != song_request:
            return
        items = ([comment] if comment else []) + [("song", path, title)]
        if bot.loop and bot.loop.is_running():
            bot.loop.call_soon_threadsafe(play_now, items)
    except Exception as e:
        import traceback
        print(f"Song Error: {e}")
        traceback.print_exc()
    finally:
        if my_req == song_request:
            song_pending = False

def line_path(char, question):
    """One voice line for question, as a file path (None on failure)."""
    try:
        indexes = pick_lines_decision(char, question, max_lines=1)
    except Exception as e:
        print(f"LLM Error ({char.name}): {e}")
        return None
    return f"{char.folder}/{char.lines[indexes[0]]}.wav" if indexes else None

def stop_song():
    """Stops the song and cancels any request still being worked on."""
    global song_request, song_pending
    print("[DEBUG] Stopping song")
    song_request += 1
    song_pending = False
    cut_audio()

SONG_TOOLS = [
    {"type": "function", "function": {
        "name": "search_youtube",
        "description": "Search YouTube. Returns up to 8 videos with id, title, channel, "
                       "duration (seconds) and view count. Call as often as needed.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "YouTube search query"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "play",
        "description": "Play this video. Ends the task.",
        "parameters": {"type": "object", "properties": {
            "video_id": {"type": "string", "description": "id from search_youtube results"},
            "why": {"type": "string", "description": "one short sentence on why this one"}},
            "required": ["video_id", "why"]}}},
]

def song_agent(request_text):
    """Runs the tool loop; returns (video_id, why)."""
    system = (
        "You are the DJ of a Finnish Discord voice-chat bot. The user asked out loud for "
        "music; the text comes from Finnish speech recognition, so names and lyrics may be "
        "misspelled or misheard. Work out what they most likely want to hear: fix misheard "
        "names, recognise songs from lyric fragments or descriptions, use the conversation "
        "and what has already been played as context, and for vague requests (a mood, a "
        "genre, 'something good', just an artist) choose a fitting, well-known song yourself. "
        "Use search_youtube to look at what is actually available, search again if the "
        "results are wrong, and prefer the official audio/music video or a clean upload of a "
        "normal song length; avoid hour-long mixes, live versions, covers, reactions and "
        "nightcore unless that is what was asked for. Then call play with the best video. "
        "Be quick: usually one or two searches are enough."
    )
    context = "\n".join(conversation[-8:])
    played = ", ".join(song_history) or "(ei mitään vielä)"
    game = game_context()   # Void Crew situation from the mod, if the game is running
    game = f"Pelitilanne: {game}\n\n" if game else ""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Keskustelu:\n{context}\n\nJo soitettu: {played}\n\n{game}Pyyntö: {request_text}"},
    ]
    seen = []   # every search hit, best-first, as a fallback
    for step in range(SONG_AGENT_MAX_STEPS):
        last = step == SONG_AGENT_MAX_STEPS - 1
        msg = _chat(messages, tool_choice={"type": "function", "function": {"name": "play"}} if last and seen else "auto")
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            messages.append({"role": "user", "content": "Use the tools: search, then call play."})
            continue
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "play" and args.get("video_id"):
                return args["video_id"], args.get("why", "")
            if name == "search_youtube":
                query = args.get("query") or request_text
                print(f"[DEBUG] Song agent searches: {query}")
                hits = search_youtube(query)
                seen.extend(h for h in hits if h["id"] not in {s["id"] for s in seen})
                result = json.dumps(hits, ensure_ascii=False)
            else:
                result = "Unknown tool or missing arguments."
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    if seen:
        return seen[0]["id"], "agent ran out of steps, took the first hit"
    said = SONG_TRIGGER.search(re.sub(r"[^\w\s]", "", request_text.lower()))
    hits = search_youtube(said.group(1) if said else request_text)
    if not hits:
        raise RuntimeError("no YouTube results")
    return hits[0]["id"], "agent found nothing, plain search"

def _chat(messages, tool_choice="auto"):
    """One OpenRouter chat-completions call with SONG_TOOLS; returns the assistant message."""
    body = {"model": SONG_MODEL, "messages": messages, "tools": SONG_TOOLS, "tool_choice": tool_choice,
            "max_tokens": SONG_AGENT_MAX_TOKENS}
    req = urllib.request.Request(
        CHAT_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "X-Title": "Ismo",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            msg = json.load(r)["choices"][0]["message"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenRouter {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    # Send back only what the API accepts as an assistant turn.
    keep = {k: msg[k] for k in ("role", "content", "tool_calls", "reasoning_details") if msg.get(k) is not None}
    keep.setdefault("content", "")
    return keep

_YDL_OPTS = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True,
             "js_runtimes": {"node": {}, "deno": {}}}

def search_youtube(query, n=8):
    """Flat YouTube search -> [{id, title, channel, duration, views}]."""
    import yt_dlp
    with yt_dlp.YoutubeDL({**_YDL_OPTS, "extract_flat": True}) as ydl:
        entries = ydl.extract_info(f"ytsearch{n}:{query}", download=False).get("entries") or []
    return [{"id": e["id"], "title": e.get("title"), "channel": e.get("channel") or e.get("uploader"),
             "duration": e.get("duration"), "views": e.get("view_count")}
            for e in entries if e.get("id")]

def download_audio(video_id):
    """Downloads a video's audio -> (file path, title).

    Downloaded rather than streamed: YouTube answers 403 when ffmpeg fetches
    the stream URL itself, while yt-dlp's own downloader gets through.
    """
    import yt_dlp
    shutil.rmtree(SONG_DIR, ignore_errors=True)   # only keep the latest song around
    with yt_dlp.YoutubeDL({**_YDL_OPTS, "format": "bestaudio/best",
                           "outtmpl": os.path.join(SONG_DIR, "%(id)s.%(ext)s")}) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    return info["requested_downloads"][0]["filepath"], info.get("title", video_id)

# --- 6c. VOID CREW LINK ---
# The IsmoLink BepInEx mod (voidcrew_mod/) POSTs game events as JSON to
# 127.0.0.1:GAME_PORT/event. Ismo reacts to the interesting ones with a voice
# line, and the latest game state goes to the song agent ("soita ...").
GAME_PORT = int(os.environ.get("GAME_PORT", "8765"))
GAME_REACT_GAP_S = 12          # min seconds between any two game reactions
GAME_TYPE_COOLDOWN_S = {       # extra per-event-type cooldown (spammy events)
    "enemy_killed": 60, "hull_breach": 40, "hull_low": 20, "void_jump": 20,
    "sector_entered": 30, "boss_phase": 30, "objective": 10,
    "ship_alert": 45, "ship_log": 20,
}
GAME_URGENT = {"ship_destroyed", "player_died"}   # skip the shared gap
GAME_STATE_FRESH_S = 30        # older snapshots mean the game isn't running

# Auto-DJ: the bot starts fitting music by itself at big game moments (a boss
# fight, a heavy battle, a long void jump), at most once per AUTO_DJ_GAP_S.
# Never over another song; "stop" works as usual. AUTO_DJ=0 in .env turns it off.
AUTO_DJ = os.environ.get("AUTO_DJ", "1") != "0"
AUTO_DJ_GAP_S = 15 * 60
AUTO_DJ_BATTLE_SIGNALS = 3     # this many combat signals...
AUTO_DJ_BATTLE_WINDOW_S = 60   # ...within this window = a heavy battle
AUTO_DJ_JUMP_DELAY_S = 20      # still in a stable void jump after this long = a long jump
AUTO_DJ_REQUESTS = {
    "boss": "Soita eeppistä, intensiivistä taistelumusiikkia: pelissä alkoi juuri pomotaistelu.",
    "battle": "Soita energistä taistelumusiikkia: pelissä on käynnissä kova avaruustaistelu.",
    "jump": "Soita jotain tunnelmallista, avaruudellista matkamusiikkia: alus on pitkällä tyhjiöhypyllä.",
}
_auto_dj_last = -AUTO_DJ_GAP_S
_combat_signals = collections.deque()
_jump_started_at = None

def auto_dj_check(ev):
    """Looks at every game event for a moment that deserves music."""
    global _jump_started_at
    t, now = ev.get("type"), time.monotonic()
    if t == "boss_phase":
        maybe_auto_music("boss")
    combat = (t in ("enemy_killed", "hull_breach", "hull_low", "player_died", "shield_down")
              or (t == "ship_alert" and ev.get("priority") in ("Critical", "Important"))
              or (t == "ship_log" and ev.get("log_type") in ("Death", "Destruction")))
    if combat:
        _combat_signals.append(now)
        while _combat_signals and now - _combat_signals[0] > AUTO_DJ_BATTLE_WINDOW_S:
            _combat_signals.popleft()
        if len(_combat_signals) >= AUTO_DJ_BATTLE_SIGNALS:
            maybe_auto_music("battle")
    if t == "void_jump":
        if ev.get("state") == "VoidJumpTravellingStable":
            _jump_started_at = now
            threading.Timer(AUTO_DJ_JUMP_DELAY_S, _auto_dj_jump_check, args=(now,)).start()
        else:
            _jump_started_at = None

def _auto_dj_jump_check(started):
    if _jump_started_at == started:   # still in the same jump
        maybe_auto_music("jump")

def maybe_auto_music(kind):
    global _auto_dj_last
    now = time.monotonic()
    if not AUTO_DJ or not listening or song_playing or song_pending or banter_on:
        return
    if now - _auto_dj_last < AUTO_DJ_GAP_S:
        return
    _auto_dj_last = now
    print(f"[DJ] Auto music for: {kind}")
    conversation.append(f"Peli: {AUTO_DJ_REQUESTS[kind]}")
    threading.Thread(target=play_song_request, args=(AUTO_DJ_REQUESTS[kind],),
                     kwargs={"auto": True}, daemon=True).start()

DEATH_CAUSES_FI = {
    "Asphyxiation": "tukehtui", "Collision": "törmäys", "Electrocution": "sähköisku",
    "Explosion": "räjähdys", "Freezing": "jäätyi", "Immolation": "paloi",
    "Penetration": "ammuttiin", "Radiation": "säteily", "Vaporization": "höyrystyi",
    "KilledByHigherPower": "korkeampi voima",
}
VOID_JUMP_FI = {
    "VoidJumpSpinningUp": "Hyppymoottori käynnistyy, valmistaudutaan tyhjiöhyppyyn.",
    "VoidJumpTravellingStable": "Alus on tyhjiöhypyssä.",
    "VoidJumpTravellingUnstable": "Tyhjiöhyppy on muuttunut epävakaaksi!",
    "VoidJumpInterdiction": "Hyppy keskeytettiin, joku veti aluksen ulos tyhjiöstä!",
    "VoidJumpApproachingDestination": "Alus saapuu hypystä perille.",
}

game_state = {}          # latest "state" snapshot from the mod (+ "_at" time)
game_events = collections.deque(maxlen=6)   # recent event descriptions
_game_last_react = {"_any": 0.0}
_game_server_started = False

def describe_game_event(ev):
    """Finnish one-liner for an event, or None if Ismo shouldn't react to it."""
    t = ev.get("type")
    if t == "ship_destroyed":
        return "Pelaajien alus räjähti ja tuhoutui!"
    if t == "player_died":
        cause = DEATH_CAUSES_FI.get(ev.get("cause", ""), "")
        return f"Pelaaja {ev.get('player') or 'joku'} kuoli" + (f" ({cause})." if cause else ".")
    if t == "objective":
        name = ev.get("name") or "tehtävä"
        return {"Started": f"Uusi tehtävä alkoi: {name}.",
                "Completed": f"Tehtävä suoritettu: {name}!",
                "Failed": f"Tehtävä epäonnistui: {name}."}.get(ev.get("state"))
    if t == "boss_phase":
        return "Pomovihollinen siirtyi uuteen, vaarallisempaan vaiheeseen!"
    if t == "enemy_killed":
        target = ev.get("target") or ""
        return f"Vihollinen tuhottiin: {target}." if target else "Vihollinen tuhottiin."
    if t == "ship_alert":
        # The game's own alerts. Only urgent ones get a spoken reaction.
        if ev.get("priority") not in ("Critical", "Important"):
            return None
        text = ev.get("message") or _pretty_event_name(ev.get("event") or ev.get("cls") or "")
        return f"Aluksen hälytys: {text}" if text else None
    if t == "ship_log":
        if ev.get("log_type") not in ("Death", "Destruction") or not ev.get("message"):
            return None
        return f"Aluksen loki: {ev['message']}"
    if t == "hull_low":
        return f"Aluksen runko on enää {round(float(ev.get('hull', 0)) * 100)} % kunnossa!"
    if t == "hull_breach":
        return "Aluksen runkoon tuli uusi reikä!"
    if t == "shield_down":
        return f"Kilpi alhaalla: {ev.get('direction', '')}!"
    if t == "shield_up":
        return f"Kilpi palautui: {ev.get('direction', '')}."
    if t == "void_jump":
        return VOID_JUMP_FI.get(ev.get("state", ""))
    if t == "sector_entered":
        return f"Alus saapui sektoriin {ev.get('sector')}."
    return None

def _pretty_event_name(name):
    """'SSE_IncomingProximityMineEvent' -> 'Incoming Proximity Mine'."""
    name = name.replace("(Clone)", "").strip()
    name = re.sub(r"^(SSE|SE|ShipStatus|Status)_", "", name)
    name = re.sub(r" 0*(\d+)$", r" \1 %", name)    # "Hull Integrity Down 070" -> "... 70 %"
    name = re.sub(r"Event$", "", name).replace("_", " ")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).strip()

_game_recent_desc = {}   # description -> time, to drop the same alert from two hooks

def handle_game_event(ev):
    t = ev.get("type")
    if t == "state":
        key = (ev.get("in_session"), ev.get("in_hub"), ev.get("sector"), ev.get("void_jump"))
        if key != tuple(game_state.get(k) for k in ("in_session", "in_hub", "sector", "void_jump")):
            print(f"[GAME] state: {ev}")
        game_state.clear()
        game_state.update(ev, _at=time.monotonic())
        return
    if t == "mod_loaded":
        print("[DEBUG] Void Crew mod connected")
        return
    auto_dj_check(ev)
    if t == "objective":
        ship_objective.update(name=ev.get("name", ""), state=ev.get("state", ""))
    if t in SHIP_CALLOUT_TYPES:
        ship_callout(ev)   # the ship computer announces these, not Ismo
    desc = describe_game_event(ev)
    if not desc:
        print(f"[GAME] (no reaction) {ev}")
        if t == "ship_alert" and ev.get("message"):
            game_events.append(f"Aluksen ilmoitus: {ev['message']}")   # context only
        return
    now = time.monotonic()
    if now - _game_recent_desc.get(desc, -99) < 5:
        return   # same thing reported by another hook
    _game_recent_desc[desc] = now
    print(f"[GAME] {desc}")
    game_events.append(desc)
    if t in SHIP_CALLOUT_TYPES:
        return   # already announced by the ship computer

    # React only when it can be heard and won't talk over something.
    if not listening or song_playing or banter_on:
        return
    # Cooldown per alert kind (each ship alert has its own), plus a shared gap.
    key = f"{t}:{ev.get('event') or ev.get('cls') or ''}" if t == "ship_alert" else t
    if now - _game_last_react.get(key, 0) < GAME_TYPE_COOLDOWN_S.get(t, 0):
        return
    if t not in GAME_URGENT and now - _game_last_react["_any"] < GAME_REACT_GAP_S:
        return
    _game_last_react[key] = _game_last_react["_any"] = now
    conversation.append(f"Peli: {desc}")
    threading.Thread(target=respond, args=(ISMO,), kwargs={
        "question": f"Void Crew -pelissä tapahtui juuri: {desc} Mikä Ismon "
                    "repliikki sopii parhaiten reaktioksi tähän?",
        "max_lines": 1,
    }, daemon=True).start()

def game_context():
    """Short Finnish summary of the game situation for the song agent ('' if not playing)."""
    if not game_state or time.monotonic() - game_state.get("_at", 0) > GAME_STATE_FRESH_S:
        return ""
    parts = []
    if game_state.get("in_hub"):
        parts.append("kotitukikohdassa (hub)")
    if game_state.get("sector"):
        parts.append(f"sektori {game_state['sector']}")
    hull = game_state.get("hull", -1)
    if hull is not None and hull >= 0:
        parts.append(f"runko {round(hull * 100)} %")
    if game_state.get("breaches", 0) and game_state["breaches"] > 0:
        parts.append(f"{game_state['breaches']} reikää rungossa")
    jump = VOID_JUMP_FI.get(game_state.get("void_jump", ""))
    if jump:
        parts.append(jump.rstrip(".!"))
    text = "Pelaajat pelaavat Void Crew -avaruuspeliä: " + ", ".join(parts) + "."
    if game_events:
        text += " Viimeisimmät tapahtumat: " + " ".join(game_events)
    return text

def start_game_server():
    """Localhost-only HTTP endpoint for the Void Crew mod (started once)."""
    global _game_server_started
    if _game_server_started:
        return
    _game_server_started = True
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                ev = json.loads(self.rfile.read(n).decode("utf-8"))
                handle_game_event(ev)
                self.send_response(204)
            except Exception as e:
                print(f"[DEBUG] Bad game event: {e}")
                self.send_response(400)
            self.end_headers()

        def log_message(self, *args):
            pass   # no access log spam

    try:
        server = ThreadingHTTPServer(("127.0.0.1", GAME_PORT), Handler)
    except OSError as e:
        print(f"[DEBUG] Void Crew link disabled, port {GAME_PORT} busy: {e}")
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[DEBUG] Void Crew link listening on 127.0.0.1:{GAME_PORT}")

# --- 6d. SHIP COMPUTER ("Computer, ...") ---
# A snarky English-speaking ship AI (see ship_computer.py). Native
# voice-to-voice: the crew member's own recorded audio goes to the model,
# which answers with speech. It gets the live telemetry from the Void Crew mod
# and also makes short callouts (shield down, breach, low hull).
import ship_computer

SHIP_WAKE = re.compile(r"\b(computer|kompuut\w*|kompjuut\w*|komputer\w*|tietokone\w*)\b")
SHIP_HISTORY_TURNS = 6                 # remembered exchanges ("Crew: ..." / "Ship: ...")
ship_history = collections.deque(maxlen=SHIP_HISTORY_TURNS * 2)
ship_objective = {"name": "", "state": ""}
_ship_lock = threading.Lock()          # one ship answer at a time

SHIP_CALLOUT_TYPES = {"shield_down", "shield_up", "hull_breach", "hull_low"}
SHIP_CALLOUT_COOLDOWN_S = {"shield_down": 8, "shield_up": 15, "hull_breach": 20, "hull_low": 15}
_ship_last_callout = {}

JUMP_EN = {
    "VoidJumpInactive": "in normal space", "VoidJumpAligning": "aligning for a void jump",
    "VoidJumpExitVectorSet": "exit vector set, ready to jump",
    "VoidJumpSpinningUp": "void drive spinning up", "VoidJumpTravellingStable": "travelling through the void",
    "VoidJumpTravellingUnstable": "in an UNSTABLE void jump", "VoidJumpInterdiction": "pulled out of the void (interdiction)",
    "VoidJumpApproachingDestination": "arriving from the void", "VoidJumpSpinningDown": "void drive spinning down",
}

def ship_status_en():
    """English telemetry for the ship computer ('' when the game isn't running)."""
    if not game_state or time.monotonic() - game_state.get("_at", 0) > GAME_STATE_FRESH_S:
        return ""
    lines = []
    if game_state.get("in_hub"):
        lines.append("Docked at the hub, not on a mission.")
    if game_state.get("sector"):
        lines.append(f"Sector: {game_state['sector']}.")
    hull = game_state.get("hull", -1)
    if hull is not None and hull >= 0:
        lines.append(f"Hull integrity: {round(hull * 100)} percent.")
    breaches = game_state.get("breaches", -1)
    if breaches is not None and breaches >= 0:
        lines.append(f"Hull breaches: {breaches}.")
    shields = game_state.get("shields") or ""
    if shields:
        parts = [p.split(":") for p in shields.split(",") if ":" in p]
        lines.append("Shields: " + ", ".join(f"{d.lower()} {v} percent" for d, v in parts) + ".")
    jump = JUMP_EN.get(game_state.get("void_jump", ""))
    if jump:
        lines.append(f"Void drive: {jump}.")
    if ship_objective["name"]:
        lines.append(f"Objective: {ship_objective['name']} ({ship_objective['state'].lower()}).")
    if game_events:
        lines.append("Recent events (Finnish log): " + " | ".join(game_events))
    return "\n".join(lines)

def ship_converse(said_text, pcm48):
    """Own thread: the crew member's audio -> ship's spoken answer."""
    if not _ship_lock.acquire(blocking=False):
        print("[SHIP] Busy, ignoring")
        return
    try:
        t = time.monotonic()
        pcm, reply = ship_computer.converse(pcm48_to_wav16k(pcm48), ship_status_en(), list(ship_history))
        if not pcm:
            print("[SHIP] No audio in reply")
            return
        path = ship_computer.write_wav(os.path.join(ship_computer.REPLY_DIR, f"reply_{int(time.time() * 1000)}.wav"), pcm)
        print(f"[SHIP] ({ship_computer.provider()}, {time.monotonic() - t:.1f}s) {reply}")
        ship_history.append(f"Crew: {said_text}")
        ship_history.append(f"Ship: {reply}")
        conversation.append(f"Aluksen tietokone: {reply}")
        if bot.loop and bot.loop.is_running():
            bot.loop.call_soon_threadsafe(play_over_song, [path])
        _cleanup_ship_replies()
    except Exception as e:
        import traceback
        print(f"[SHIP] Error: {e}")
        traceback.print_exc()
    finally:
        _ship_lock.release()

def _cleanup_ship_replies(keep=20):
    try:
        files = sorted(os.listdir(ship_computer.REPLY_DIR))
        for f in files[:-keep]:
            os.remove(os.path.join(ship_computer.REPLY_DIR, f))
    except OSError:
        pass

def ship_callout_text(ev):
    t = ev.get("type")
    if t == "shield_down":
        return f"{ev.get('direction', '')} shield down!".strip().capitalize()
    if t == "shield_up":
        return f"{ev.get('direction', '')} shield restored.".strip().capitalize()
    if t == "hull_breach":
        return "Hull breach detected!"
    if t == "hull_low":
        # Rounded to the mod's thresholds so each phrase is cached once.
        pct = min((75, 50, 25, 10), key=lambda p: abs(p - float(ev.get("hull", 0)) * 100))
        return f"Warning: hull integrity at {pct} percent!"
    return None

def ship_prewarm_callouts():
    """Background: generate every fixed callout once, so even the first one is instant."""
    events = [{"type": t, "direction": d} for t in ("shield_down", "shield_up")
              for d in ("Front", "Right", "Rear", "Left")]
    events += [{"type": "hull_breach"}] + [{"type": "hull_low", "hull": p / 100} for p in (75, 50, 25, 10)]
    for ev in events:
        try:
            ship_computer.say(ship_callout_text(ev))
        except Exception as e:
            print(f"[SHIP] Prewarm failed: {e}")
            return

def ship_callout(ev):
    """Short spoken alert in the ship's voice (cached phrases, so instant after the first time)."""
    t, now = ev.get("type"), time.monotonic()
    key = f"{t}:{ev.get('direction', '')}"
    if not listening or now - _ship_last_callout.get(key, -99) < SHIP_CALLOUT_COOLDOWN_S.get(t, 10):
        return
    _ship_last_callout[key] = now
    text = ship_callout_text(ev)
    if not text:
        return

    def run():
        try:
            path = ship_computer.say(text)
            print(f"[SHIP] Callout: {text}")
            if bot.loop and bot.loop.is_running():
                bot.loop.call_soon_threadsafe(play_over_song, [path])
        except Exception as e:
            print(f"[SHIP] Callout failed: {e}")
    threading.Thread(target=run, daemon=True).start()

# --- 7. DISCORD EVENTS ---
@bot.event
async def on_ready():
    print(f'Logged in as {bot.user}')
    # Start the transcript dispatch worker in the background
    threading.Thread(target=process_audio, daemon=True).start()
    threading.Thread(target=dave_watchdog, daemon=True).start()
    threading.Thread(target=banter_loop, daemon=True).start()
    start_game_server()
    if not AGENT_URL:
        try:
            agent.start()
        except OSError as e:
            print(f"[AGENT] Not started, port busy: {e}")
    threading.Thread(target=ship_prewarm_callouts, daemon=True).start()

async def connect_and_listen(channel):
    """Joins the voice channel and starts the sink. Returns an error message, or None."""
    global current_voice_client, listening
    print(f"[DEBUG] Connecting to voice '{channel.name}' (id={channel.id}) in guild '{channel.guild.name}'...")
    try:
        current_voice_client = await channel.connect(timeout=30.0, reconnect=True)
    except Exception as e:
        print(f"[DEBUG] channel.connect() FAILED: {type(e).__name__}: {e}")
        import traceback; traceback.print_exc()
        return "En paassyt voiceen (connect failed)"

    # Poll until the handshake (session description / secret key) actually
    # completes — is_connected() is often False right after connect() returns.
    for i in range(50):  # up to ~10s
        if current_voice_client.is_connected():
            break
        if i % 5 == 0:
            print(f"[DEBUG] waiting for voice handshake... is_connected={current_voice_client.is_connected()} ({i * 0.2:.1f}s)")
        await asyncio.sleep(0.2)

    print(f"[DEBUG] Voice client connected: {current_voice_client.is_connected()}")
    print(f"[DEBUG] Voice channel: {current_voice_client.channel}")
    if not current_voice_client.is_connected():
        print("[DEBUG] Voice never reached connected state — aborting. See discord_debug.log for the gateway trace.")
        try:
            await current_voice_client.disconnect(force=True)
        except Exception:
            pass
        return "Voice-yhteys ei auennut (handshake failed)"

    # Start listening/recording
    async def recording_finished(sink, *args):
        print(f"[DEBUG] Recording finished callback triggered")

    try:
        sink = StreamSink()
        print(f"[DEBUG] Starting recording with StreamSink...")
        current_voice_client.start_recording(sink, recording_finished, channel)
        print(f"[DEBUG] Recording started successfully")
        listening = True
    except Exception as e:
        print(f"Recording error: {e}")
        return "Joku meni vikaan"

    # NOTE: self-mute-on-join removed. Calling change_voice_state()
    # mid-session disrupts py-cord 2.8.0's WIP voice receiver and stops
    # inbound audio. Hiljaa mode is still the default *behaviour*
    # (ismoTalking=False -> only replies when named); we just don't
    # toggle the Discord mute icon. ("puhutaan" still flips the icon.)
    return None

async def rejoin_voice():
    """Drops and re-establishes the voice connection (fresh DAVE session)."""
    global current_voice_client, listening
    vc = current_voice_client
    if vc is None:
        return
    channel = vc.channel
    print(f"[DEBUG] Rejoining voice '{channel.name}' to recover audio...")
    listening = False
    try:
        vc.stop_recording()
    except Exception:
        pass
    try:
        await vc.disconnect(force=True)
    except Exception:
        pass
    current_voice_client = None
    await asyncio.sleep(1.0)
    error = await connect_and_listen(channel)
    print(f"[DEBUG] Rejoin {'failed: ' + error if error else 'done'}")

@bot.command()
async def join(ctx):
    if ctx.author.voice:
        # Ack the interaction immediately so Discord doesn't time it out.
        # The voice handshake can take >3s; without this Discord shows
        # "The application did not respond" and invalidates the interaction.
        await ctx.defer(ephemeral=True)

        error = await connect_and_listen(ctx.author.voice.channel)
        if error:
            await ctx.respond(error, ephemeral=True)
            return

        # Play random greeting when joining
        if GREETING_FILES:
            greeting_file = random.choice(GREETING_FILES)
            if os.path.exists(greeting_file):
                queue_audio(greeting_file)
        await ctx.respond("Täältä tullaan", ephemeral=True)
    else:
        await ctx.respond("Ei ole voicessa", ephemeral=True)

@bot.command()
async def leave(ctx):
    global current_voice_client, listening
    if ctx.voice_client:
        if banter_on:
            stop_banter()
        listening = False
        ctx.voice_client.stop_recording()
        await ctx.voice_client.disconnect()
        current_voice_client = None
        await ctx.respond("Hyvää päivänjatkoa", ephemeral=True)

# Signal handler for clean shutdown
def signal_handler(sig, frame):
    print("\n[DEBUG] Shutting down...")
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# Start Bot
bot.run(BOT_TOKEN)
