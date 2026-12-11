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

# Which computer plays the game: PLAY_ON=mac or PLAY_ON=pc in .env.
#   mac: the agent runs on the Mac, reached at AGENT_URL (see MAC_SETUP.md).
#   pc:  the agent runs inside this bot, on this PC; AGENT_URL is ignored.
PLAY_ON = os.environ.get("PLAY_ON", "mac").strip().lower()
if PLAY_ON not in ("mac", "pc"):
    sys.exit(f"PLAY_ON must be 'mac' or 'pc', not {PLAY_ON!r}")
AGENT_URL = os.environ.get("AGENT_URL", "").strip() if PLAY_ON == "mac" else ""
if PLAY_ON == "mac" and not AGENT_URL:
    sys.exit("PLAY_ON=mac needs AGENT_URL in .env (or set PLAY_ON=pc).")
print(f"[AGENT] Playing on {PLAY_ON.upper()}" + (f" ({AGENT_URL})" if AGENT_URL else ""))


# Ismo answers an order with one of these: okay lines when the agent took it,
# refusal lines when it couldn't (game not in front, no such post, no route...).
ORDER_OK_LINES = ["asiahan_on_sitten_sille_selvä", "ilman_muuta", "joo_joo_ilman_muuta", "kyllä_tietysti_totta_kai", "no_totta_kai",
                  "tottakai", "selvä_selvä_selvä", "no_siitä_siitä_siitä", "täältä_tullaan", "tullaan_tullaan_tullaan",
                  "ei_muuta_ku_viitta_päälle_ja_menoks", "nyt_me_tehdään_näin", "totta_kai_niinpä_tietysti"]
ORDER_FAIL_LINES = ["no_ei_tietenkään_se_käy", "en_tiedä", "no_eihän_tästä_mitään_tule", "eihän_mulla_oo_osaa_eikä_arpaa_tässäkään",
                    "mitä_mitä_mitä", "ai_hitto"]
ORDER_FAIL_PREFIXES = ("ohitettu", "ei ", "virhe", "jo siellä")
ACK_KINDS = ("goto", "goto_place", "use_terminal", "fix_ship", "lightspeed", "load_missile", "gravity_scoop", "stand_up", "move", "turn", "jump", "record_start", "record_stop")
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


def run_agent_command(cmd):
    """Sends one command to the agent (remote or in-process) and returns its status text."""
    try:
        if AGENT_URL:
            result = agent.send_command(AGENT_URL, cmd)
        else:
            result = agent.handle_command(cmd)
    except Exception as e:
        result = f"virhe: {e}"
    result = str(result)
    print(f"[MOVE] {cmd['kind']}: {result}")
    return result


def ack_result(cmd, result):
    """Ismo confirms (or refuses) an order out loud."""
    if cmd["kind"] in ACK_KINDS:
        if result.startswith("jo siellä"):
            say_ack(True, ["no_täällähän_minä"])      # already there
        else:
            say_ack(not result.startswith(ORDER_FAIL_PREFIXES))


def agent_command(cmd):
    """Sends a parsed movement/navigation command to the agent in the background,
    and has Ismo confirm (or refuse) the order out loud."""
    threading.Thread(target=lambda: ack_result(cmd, run_agent_command(cmd)), daemon=True).start()


# Long tasks: when one ends, Ismo says something fitting (the decision model picks the
# line for how it went). Any newer command cancels the wait (_task_token changes).
TASK_DONE_EVENTS = {
    "fix_ship": ("Ismo sai juuri aluksen käynnistettyä: homunculus on keskustietokoneessa, "
                 "keskustietokone on päällä ja hyppymoottorit latautuvat. Alus on valmis lähtöön.",
                 "Ismo yritti käynnistää aluksen (homunculus keskustietokoneeseen, tietokone päälle, "
                 "hyppymoottorit latautumaan), mutta se epäonnistui: {status}."),
    "load_missile": ("Ismo haki ohjuksen valmistimesta ja latasi sen ohjuslaukaisimeen (tai sen "
                     "viereiselle hyllylle). Ohjus on valmiina.",
                     "Ismo yritti ladata ohjusta laukaisimeen, mutta se epäonnistui: {status}."),
    "gravity_scoop": ("Ismo kävi kääntämässä aluksen imun (gravity scoop) kytkimestä. Imu on nyt "
                      "niin kuin pyydettiin.",
                      "Ismo yritti kääntää imua (gravity scoop) päälle tai pois, mutta se epäonnistui: {status}."),
    # Success: no comment, he already said "nyt mennään" and the jump itself is a game event.
    "lightspeed": (None,
                   "Ismo yritti viedä aluksen valonnopeuteen (tyhjiöhyppy), mutta se epäonnistui: {status}."),
}
# Said in the middle of a task, when the agent's status reaches this phase.
TASK_PHASE_EVENTS = {
    "lightspeed": {"helm on": "Ismo istuu pilotin paikalla, ruori on päällä ja hän on lähdössä "
                              "valonnopeuteen: nyt mennään! Kaikkien pitää istua paikoillaan."},
}
TASK_DONE_QUESTION = ("Mikä Ismon repliikki sopii parhaiten siihen, mitä pelissä juuri tapahtui "
                      "(keskustelun viimeinen viesti)? Ismo kommentoi sitä kavereilleen.")
TASK_TIMEOUT_S = 300
_task_token = 0


def agent_status():
    """The agent's navigator status text ("starting", "arrived", "failed: ..."), or ""."""
    try:
        if AGENT_URL:
            with urllib.request.urlopen(AGENT_URL.rstrip("/") + "/status", timeout=1.5) as r:
                return json.load(r).get("navigator", "")
        return agent.navigator.status
    except Exception:
        return ""


def watch_task(cmd):
    """After a long task starts, waits for it to end and has Ismo comment on it."""
    global _task_token
    _task_token += 1
    events = TASK_DONE_EVENTS.get(cmd["kind"])
    if not events:
        return
    token = _task_token
    phases = dict(TASK_PHASE_EVENTS.get(cmd["kind"], {}))

    def wait():
        time.sleep(1.0)
        end = time.monotonic() + TASK_TIMEOUT_S + (600 if phases else 0)
        while time.monotonic() < end:
            if token != _task_token:
                return                      # another command took over
            st = agent_status()
            if st in phases:
                conversation.append(f"Peli: {phases.pop(st)}")
                respond(ISMO, TASK_DONE_QUESTION)
            ok = st.startswith("arrived")
            if ok or st.startswith(("failed", "error", "no route")):
                text = events[0] if ok else events[1].format(status=st)
                print(f"[MOVE] {cmd['kind']} done: {st}")
                if text:
                    conversation.append(f"Peli: {text}")
                    respond(ISMO, TASK_DONE_QUESTION)
                return
            time.sleep(0.5)

    threading.Thread(target=wait, daemon=True).start()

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
# OpenRouter Decisions API (LiquidAI d1.3-ultra). This model
# doesn't generate text: it scores a fixed list of options, so we hand it the
# voice lines as options and play the most probable one(s).
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    sys.exit("OPENROUTER_API_KEY not set (add it to .env or the environment).")
# d1.3-ultra beat Jev 1.14 on Finnish line picks at half the cost (Dec 2026 benchmark).
DECISION_MODEL = os.environ.get("DECISION_MODEL", "liquid/d1.3-ultra")
DECISION_URL = "https://openrouter.ai/api/alpha/decisions"
DECISION_MAX_LINES = 3        # play at most this many lines per reply
DECISION_MAX_OPTIONS = 255    # API limit per choice question; more lines -> random subset
# Multi-line replies: with the first line, the model also picks how many lines
# the reply needs (1-3). Each extra line is then chosen as a follow-up to what
# he already said (its own call, made while the previous clip plays).
REPLY_LENGTH_CRITERIA = {
    "1": "Yksi repliikki riittää: lyhyt kuittaus, tervehdys, kyllä/ei-vastaus tai nopea reaktio.",
    "2": "Kaksi repliikkiä: hänellä on sanottavaa enemmän, esimerkiksi vastaus ja perään "
         "kommentti, vastakysymys, uhkaus tai tunteenpurkaus.",
    "3": "Kolme repliikkiä: iso tunnereaktio, kova suuttumus tai innostus, tai tilanne, "
         "jossa hän selittää tai paasaa pidempään.",
}
REPLY_STOP = "stop"           # follow-up option: the reply is already complete

# Speech-to-text, also through OpenRouter. Synchronous: the sink cuts
# utterances itself (see StreamSink) and sends each one as a WAV clip.
TRANSCRIBE_MODEL = os.environ.get("TRANSCRIBE_MODEL", "microsoft/mai-transcribe-2.5")
TRANSCRIBE_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
TRANSCRIBE_LANGUAGE = "fi"
# Biases toward the names and Ismo's game commands (short commands are easily misheard,
# e.g. "Ismo alus kuntoon" came out as "Ismo, aluskunta.").
TRANSCRIBE_PROMPT = ("Keskustelu Ismo Laitelan ja Seppo Taalasmaan kanssa. Ismo alus kuntoon. "
                     "Ismo alukseen. Ismo valonnopeuteen. Ismo lataa ohjuksia. Ismo ruoriin. Ismo laita imu päälle. Ismo laita imu pois. "
                     "Ismo skippaa. Ismo skip.")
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
# "Ismo skip": drop the current song and play another one right away.
# Speech recognition writes it many ways ("skip", "skippaa", "skipataan", "skippi"),
# and over music "skippaa" can lose its s ("Ismos kippaa", "kippaa"); not "kippis".
SONG_SKIP = re.compile(r"(?:\b|(?<=ismo)|(?<=isma))(?:skip\w*|kipp?aa\w*|kipataan|seuraava (?:biisi|kappale)|"
                       r"vaihda (?:biisi\w*|kappale\w*)|next)\b")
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
        self.recent = collections.deque(maxlen=6)   # ~2 replies (a reply can be 3 lines)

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
    "voice_lines/täällä_tehdään_työt_sillä_tavalla_kun_mä_haluan.wav",
    "voice_lines/terve.wav",
    "voice_lines/toivottavasti_meikäläinen_ei_ammu_hengiltä_ketään_kaksijalkaista.wav",
    "voice_lines/uh.wav",
    "voice_lines/ei_muuta_ku_viitta_päälle_ja_menoks.wav",
    "voice_lines/wow.wav",
    "voice_lines/lallallaa.wav",
    "voice_lines/katos_katos_katos.wav"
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

# py-cord's receive UDP keep-alive has `delay = 5000` (meant as ms) but sleeps it in
# seconds: one packet, then nothing for 83 minutes. While nobody talks and Ismo plays
# nothing, the router's UDP mapping then expires (minutes) and Discord's audio no longer
# reaches the bot: connected, but deaf, until a restart. Send it every 5 s as intended.
from discord.voice.receive.reader import UDPKeepAlive
UDPKeepAlive.delay = 5

WATCHDOG_WINDOW_S = 2.0
WATCHDOG_BAD_WINDOWS = 3      # ~6 s of only undecryptable audio -> rejoin
WATCHDOG_COOLDOWN_S = 30      # don't rejoin more often than this

def dave_watchdog():
    """Every couple of seconds, check whether incoming audio still decrypts."""
    bad_windows, last_rejoin = 0, 0.0
    next_health = time.monotonic() + 60
    while True:
        time.sleep(WATCHDOG_WINDOW_S)
        if time.monotonic() > next_health:
            next_health = time.monotonic() + 300
            reader = getattr(current_voice_client, "_reader", None) if current_voice_client else None
            ka = getattr(reader, "keep_alive", None) if reader else None
            if ka is not None:
                print(f"[DEBUG] Voice health: UDP keep-alive packets sent {ka.counter}, "
                      f"listening {listening}")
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
        transcription_queue.put(text)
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
        full_text = item
        try:
            handle_transcript(full_text)
        except Exception as e:
            import traceback
            print(f"Error in processing: {e}")
            traceback.print_exc()

def handle_transcript(full_text):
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

    # --- "Ismo seis": instant brake for the game character, no model call ---
    # Other game actions are picked by the decision model (ismo_turn).
    if ismo_at is not None and GAME_STOP.search(text_clean):
        if game_input.moving() or AGENT_URL or agent.navigator.busy():
            agent_command({"kind": "stop"})
        watch_task({"kind": "_none"})       # no "done" comment for a task he was told to stop
        conversation.append(f"Käyttäjä: {full_text}")
        if song_playing or song_pending:
            stop_song()
        return

    # --- "Ismo skip": stop this song and play another one that fits the same request ---
    if ismo_at is not None and SONG_SKIP.search(text_clean):
        conversation.append(f"Käyttäjä: {full_text}")
        skip_song()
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
        auto_dj_pause()   # they wanted quiet: don't start the next auto song right away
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
        if char is ISMO and ismo_at is not None:
            ismo_turn()        # named: may act in the game instead of talking
        else:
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
    reply to the latest message). Each line is queued as soon as it's
    picked, so follow-up lines are chosen while the first one plays.
    """
    try:
        pick_lines_decision(char, question, max_lines, on_pick=lambda i: play_lines(char, [i]))
    except Exception as e:
        print(f"LLM Error ({char.name}): {e}")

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

def reply_question(char, question=None):
    """The decision-model question "which of char's lines fits best?".

    A choice question takes at most 255 options. To keep it to one call, a
    character with more lines gets a random 255 of them each time (special
    "!...!" lines are always included).
    """
    del conversation[:-8]
    instructions = f"{char.persona}\n\n" + (question or (
        f"Mikä {char.genitive} repliikki sopii parhaiten "
        "vastaukseksi keskustelun viimeiseen viestiin?"
    ))
    return {"type": "choice", "instructions": instructions, "criteria": _line_criteria(char)}

def _line_criteria(char, exclude=(), reserve=0):
    """char's lines as choice options, minus recent/excluded ones, at most
    DECISION_MAX_OPTIONS - reserve of them ("!...!" lines always kept)."""
    keys = [k for k in char.options if k not in char.recent and k not in exclude]
    room = DECISION_MAX_OPTIONS - reserve
    if len(keys) > room:
        pinned = [k for k in keys if char.lines[int(k[1:]) - 1].startswith("!")]
        rest = [k for k in keys if k not in pinned]
        keys = pinned + random.sample(rest, room - len(pinned))
    return {k: char.options[k] for k in keys}

def length_question(char):
    """The decision-model question "how many lines does this reply need?"."""
    return {"type": "choice", "criteria": REPLY_LENGTH_CRITERIA, "instructions": (
        f"{char.persona}\n\nKuinka monella repliikillä {char.name} vastaa keskustelun "
        "viimeiseen viestiin? Useimmiten yksi riittää; useampi vain, kun hänellä on "
        "oikeasti enemmän sanottavaa.")}

def followup_question(char, said):
    """The decision-model question "which line continues what he just said?"."""
    criteria = {REPLY_STOP: "Ei jatketa: vastaus on jo valmis, lisärepliikki olisi turha tai toistoa."}
    criteria.update(_line_criteria(char, exclude=said, reserve=1))
    spoken = " ".join(char.options[k] for k in said)
    return {"type": "choice", "criteria": criteria, "instructions": (
        f"{char.persona}\n\n{char.name} aloitti juuri vastauksensa keskustelun viimeiseen "
        f"viestiin sanomalla: \"{spoken}\". Mikä {char.genitive} repliikki jatkaa tätä "
        "vastausta luontevimmin samassa puheenvuorossa? Valitse repliikki, joka tuo jotain "
        "uutta (ei samaa asiaa toisin sanoin), tai 'stop', jos vastaus on jo valmis.")}

def reply_picks(char, answer, max_lines=DECISION_MAX_LINES, length_answer=None, on_pick=None):
    """0-based char.lines indexes for a reply: the answer's winner, then (if
    length_answer asks for more) follow-up lines picked one by one. on_pick(index)
    is called as each line is chosen. Logs it and adds it to the conversation."""
    first, p = _ranked(answer)[0]
    want = 1
    if max_lines > 1 and length_answer:
        try:
            want = max(1, min(max_lines, int(_ranked(length_answer)[0][0])))
        except (TypeError, ValueError):
            pass
    picks, probs = [first], [p]
    if on_pick:
        on_pick(int(first[1:]) - 1)
    state = "\n".join(conversation[-8:])
    while len(picks) < want:
        said_so_far = " ".join(char.options[k] for k in picks)
        try:
            ans = _decide(f"{state}\n{char.name}: {said_so_far}",
                          {"next": followup_question(char, picks)})["next"]
        except Exception as e:
            print(f"LLM Error ({char.name}, follow-up): {e}")
            break
        k, p = _ranked(ans)[0]
        if k == REPLY_STOP or k in picks or k not in char.options:
            break
        picks.append(k)
        probs.append(p)
        if on_pick:
            on_pick(int(k[1:]) - 1)
    char.recent.extend(picks)
    said = [char.options[k] for k in picks]
    print(f"{char.name}: {said} (p={[round(p, 2) for p in probs]}, wanted {want})")
    conversation.append(f"{char.name}: {' '.join(said)}")
    return [int(k[1:]) - 1 for k in picks]

def pick_lines_decision(char, question=None, max_lines=DECISION_MAX_LINES, on_pick=None):
    """Asks the decision model (OpenRouter Decisions API) which of the
    character's lines best answer the latest message in the conversation
    (and, if max_lines > 1, how many lines the reply needs)."""
    questions = {"reply": reply_question(char, question)}
    if max_lines > 1:
        questions["length"] = length_question(char)
    answers = _decide("\n".join(conversation[-8:]), questions)
    return reply_picks(char, answers["reply"], max_lines, answers.get("length"), on_pick)

def play_lines(char, indexes):
    for index in indexes:
        if 0 <= index < len(char.lines):
            file_path = f"{char.folder}/{char.lines[index]}.wav"
            try:
                if bot.loop and bot.loop.is_running():
                    bot.loop.call_soon_threadsafe(queue_audio, file_path)
            except RuntimeError:
                print("[DEBUG] Event loop closed, skipping audio playback")

# --- 5a. GAME ACTIONS ---
# When Ismo is named and his character is in the game, the decision model gets the
# actions possible right now (from the agent: posts on the ship, places in the hub,
# walking...) next to the usual "which line" question, in the same call. It decides
# from the meaning of the sentence; there are no fixed command words.
ACTION_NONE = "none"
ACTION_MIN_P = 0.5        # the top choice, if an action, must be at least this probable, else he just talks
GAME_STOP = re.compile(r"\b(seis|pysähdy\w*|pysähty\w*|pysäytä|stop|stoppaa)\b")

def current_actions():
    """{"where", "actions"} from the agent; no actions if the game isn't running."""
    try:
        return agent.fetch_actions(AGENT_URL) if AGENT_URL else agent.available_actions()
    except Exception as e:
        print(f"[AGENT] Action list failed: {e}")
        return {"where": "", "actions": []}

def ismo_turn():
    """Ismo was named: act in the game if that's what was asked, otherwise answer."""
    ctx = current_actions()
    actions = ctx.get("actions") or []
    if not actions:
        respond(ISMO)
        return
    by_id = {a["id"]: a for a in actions}
    criteria = {ACTION_NONE: "Ei mitään pelitoimintoa: viesti on pelkkää puhetta, kysymys tai jotain muuta."}
    criteria.update({a["id"]: a["label"] for a in actions})
    action_q = {"type": "choice", "criteria": criteria, "instructions": (
        "Ismo ohjaa omaa pelihahmoaan Void Crew -avaruuspelissä. " + ctx.get("where", "") +
        " Pyytääkö keskustelun viimeinen viesti Ismoa tekemään pelissä jotain? Valitse se toiminto, "
        "joka parhaiten vastaa pyynnön tarkoitusta, tai 'none' jos viesti ei pyydä mitään toimintoa. "
        "Viestit ovat puheentunnistuksen tekstiä: komennot ovat usein lyhyitä ilman verbiä ja sanat "
        "voivat olla vähän väärin kuultuja. Esimerkiksi 'Ismo alus kuntoon' (myös väärin kuultuna "
        "'aluskunta', 'alus kunto') tarkoittaa alus kuntoon -tehtävää, 'Ismo alukseen' tarkoittaa "
        "mene alukseen.")}
    try:
        answers = _decide("\n".join(conversation[-8:]), {"action": action_q, "reply": reply_question(ISMO),
                                                          "length": length_question(ISMO)})
    except Exception as e:
        print(f"LLM Error (Ismo): {e}")
        return
    ranked = _ranked(answers["action"])
    choice, prob = ranked[0]
    print(f"[MOVE] Decision: {by_id[choice]['label'] if choice in by_id else 'ei toimintoa'} (p={prob:.2f})")
    if choice in by_id and prob >= ACTION_MIN_P:
        cmd = by_id[choice]["cmd"]
        conversation.append(f"Ismo (pelissä): {by_id[choice]['label']}")
        result = run_agent_command(cmd)
        ack_result(cmd, result)
        if result.startswith("menossa"):
            watch_task(cmd)
        else:
            watch_task({"kind": "_none"})   # cancels any older wait
        return
    reply_picks(ISMO, answers["reply"], length_answer=answers.get("length"),
                on_pick=lambda i: play_lines(ISMO, [i]))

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
    from where it was cut."""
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
# video that best fits what the user most likely wants. It chooses as Ismo
# (his persona and taste), so vague requests get songs Ismo would pick.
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
song_last_request = None   # what was asked for the latest song (so "skip" can find another)

def play_song_request(request_text, auto=False, origin=None):
    """Own thread: confirm, run the agent, download, then comment + play.

    auto=True is the auto-DJ (nobody asked), so Ismo skips the "okay!" line
    and only comments when the song starts. origin is the original request
    when this one replaces a skipped song, so repeated skips stay on topic.
    """
    global song_request, song_pending, song_last_request
    song_request += 1
    my_req = song_request
    song_pending = True
    song_last_request = origin or request_text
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

def skip_song():
    """Stops the current song (or the one being looked up) and starts another.

    The new one fits the same request as the skipped one: a skipped battle
    song gets another battle song, a skipped "jotain surullista" another sad one.
    """
    skipped = (current_song or {}).get("title") if song_playing else None
    original = song_last_request
    if song_playing or song_pending:
        stop_song()
    if original:
        why = f"Edellinen kappale ({skipped}) skipattiin" if skipped else "Edellinen valinta skipattiin"
        request = (f"{why}, eli se ei kelvannut. Soita heti jokin toinen kappale, joka sopii "
                   f"alkuperäiseen pyyntöön, mutta ei samaa kappaletta. Alkuperäinen pyyntö: {original}")
    else:
        request = original = "Soita jotain hyvää."   # nothing played yet: Ismo picks
    print(f"[DEBUG] Skip: {skipped or '(nothing playing)'} -> new song")
    threading.Thread(target=play_song_request, args=(request,), kwargs={"origin": original},
                     daemon=True).start()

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
        "You are Ismo Laitela, choosing music in a Finnish Discord voice chat. Your persona:\n"
        f"{ISMO.persona}\n\n"
        "Pick songs the way Ismo would. When someone names a specific song or artist, play "
        "what they asked for: Ismo knows the customer gets what they pay for. But whenever "
        "the request leaves room (a mood, a genre, 'something good', 'jotain', just an "
        "artist, or a game situation), choose by Ismo's own taste, not by generic popularity "
        "charts: a forty-something Helsinki shop owner who loves Finnish iskelmä, schlager, "
        "suomirock, tango and old-school Finnish hits, big emotional ballads, songs about "
        "money, luck, love and hard times, and the odd 80s/90s classic; gambling, toughness "
        "and heartbreak themes suit him. Prefer Finnish artists when it fits. Search YouTube "
        "with the queries Ismo would think of (e.g. a Finnish artist or song name), not with "
        "the vague request copied word for word.\n\n"
        "The request comes from Finnish speech recognition, so names and lyrics may be "
        "misspelled or misheard: fix misheard names, recognise songs from lyric fragments or "
        "descriptions, and use the conversation and what has already been played as context "
        "(don't repeat songs). Use search_youtube to look at what is actually available, "
        "search again if the results are wrong, and prefer the official audio/music video or "
        "a clean upload of a normal song length; avoid hour-long mixes, live versions, "
        "covers, reactions and nightcore unless that is what was asked for. Then call play "
        "with the best video; write 'why' in Ismo's voice, in Finnish. "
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
# GAME_PORT/event: from the Mac with PLAY_ON=mac, from this PC with PLAY_ON=pc
# (see game_event_source). Ismo reacts to the interesting ones with a voice
# line, and the latest game state goes to the song agent ("soita ...").
GAME_PORT = int(os.environ.get("GAME_PORT", "8765"))
GAME_REACT_GAP_S = 12          # min seconds between any two game reactions
GAME_TYPE_COOLDOWN_S = {       # extra per-event-type cooldown (spammy events)
    "enemy_killed": 60, "void_jump": 20,
    "sector_entered": 30, "boss_phase": 30, "objective": 10,
}
GAME_URGENT = {"ship_destroyed", "player_died"}   # skip the shared gap
# Ship status events: logged as context (and auto-DJ signals), but Ismo stays quiet.
GAME_SILENT = {"ship_alert", "ship_log", "hull_low", "hull_breach", "shield_down", "shield_up"}
GAME_STATE_FRESH_S = 30        # older snapshots mean the game isn't running

# Auto-DJ: the bot starts fitting music by itself during gameplay: at game
# moments (boss fight, battle, void jump, new mission or sector), and as
# background music when the game has been quiet for AUTO_DJ_IDLE_S.
# Gaps count from when music last stopped, not from when it started.
# Never over another song; "stop" works as usual. AUTO_DJ=0 in .env turns it off.
AUTO_DJ = os.environ.get("AUTO_DJ", "1") != "0"
AUTO_DJ_GAP_S = int(os.environ.get("AUTO_DJ_GAP_S", 2 * 60))    # silence needed before a moment's song
AUTO_DJ_IDLE_S = int(os.environ.get("AUTO_DJ_IDLE_S", 4 * 60))  # silence before background music (0 = never)
AUTO_DJ_AFTER_STOP_S = 10 * 60  # after someone says "stop", leave the music off this long
AUTO_DJ_BATTLE_SIGNALS = 2     # this many combat signals...
AUTO_DJ_BATTLE_WINDOW_S = 90   # ...within this window = a battle
AUTO_DJ_JUMP_DELAY_S = 10      # still in a stable void jump after this long = a long jump
AUTO_DJ_REQUESTS = {
    "boss": "Soita eeppistä, intensiivistä taistelumusiikkia: pelissä alkoi juuri pomotaistelu.",
    "battle": "Soita energistä taistelumusiikkia: pelissä on käynnissä avaruustaistelu.",
    "jump": "Soita jotain tunnelmallista, avaruudellista matkamusiikkia: alus on pitkällä tyhjiöhypyllä.",
    "mission": "Soita jotain tsemppaavaa, vauhdikasta musiikkia: pelissä alkoi juuri uusi tehtävä.",
    "sector": "Soita jotain seikkailuhenkistä musiikkia: alus saapui juuri uuteen avaruuden sektoriin.",
    "explore": "Soita jotain sopivaa taustamusiikkia: pelaajat lentävät aluksella ja tutkivat avaruutta.",
    "hub": "Soita rentoa taustamusiikkia: pelaajat ovat pelin aulassa valmistautumassa seuraavaan lentoon.",
}
_auto_dj_lock = threading.Lock()
_music_quiet_since = time.monotonic()   # when music last stopped (or bot start)
_auto_dj_paused_until = 0.0             # set by "stop", so the DJ doesn't restart right away
_combat_signals = collections.deque()
_jump_started_at = None

def auto_dj_check(ev):
    """Looks at every game event for a moment that deserves music."""
    global _jump_started_at
    t, now = ev.get("type"), time.monotonic()
    if t == "boss_phase":
        maybe_auto_music("boss")
    if t == "objective" and ev.get("state") == "Started":
        maybe_auto_music("mission")
    if t == "sector_entered":
        maybe_auto_music("sector")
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

def maybe_auto_music(kind, gap_s=None):
    """Starts a song for this game moment if music has been off for gap_s."""
    global _music_quiet_since
    gap_s = AUTO_DJ_GAP_S if gap_s is None else gap_s
    with _auto_dj_lock:
        now = time.monotonic()
        if not AUTO_DJ or not listening or song_playing or song_pending or banter_on:
            return
        if now < _auto_dj_paused_until or now - _music_quiet_since < gap_s:
            return
        _music_quiet_since = now   # the quiet period ends; auto_dj_loop keeps it current while playing
        print(f"[DJ] Auto music for: {kind}")
        conversation.append(f"Peli: {AUTO_DJ_REQUESTS[kind]}")
        threading.Thread(target=play_song_request, args=(AUTO_DJ_REQUESTS[kind],),
                         kwargs={"auto": True}, daemon=True).start()

def auto_dj_pause():
    """Someone asked for the music to stop: no auto songs for a while."""
    global _auto_dj_paused_until
    _auto_dj_paused_until = time.monotonic() + AUTO_DJ_AFTER_STOP_S

_auto_dj_loop_started = False

def auto_dj_loop():
    """Tracks when music last stopped, and plays background music in a quiet game."""
    global _music_quiet_since, _auto_dj_loop_started
    if _auto_dj_loop_started:   # on_ready runs again after a reconnect
        return
    _auto_dj_loop_started = True
    while True:
        time.sleep(10)
        now = time.monotonic()
        if song_playing or song_pending:
            _music_quiet_since = now
            continue
        fresh = game_state and now - game_state.get("_at", 0) <= GAME_STATE_FRESH_S
        if AUTO_DJ_IDLE_S and fresh and game_state.get("in_session", True):
            if game_state.get("in_hub"):
                kind = "hub"
            elif VOID_JUMP_FI.get(game_state.get("void_jump", "")):
                kind = "jump"
            else:
                kind = "explore"
            maybe_auto_music(kind, gap_s=AUTO_DJ_IDLE_S)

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

    # React only when it can be heard and won't talk over something.
    if t in GAME_SILENT or not listening or song_playing or banter_on:
        return
    # Cooldown per event type, plus a shared gap.
    key = t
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

def game_event_source():
    """(bind address, allowed sender IPs) for the Void Crew link.

    The events come from the game Ismo plays in: with PLAY_ON=mac that's the
    Mac's IsmoLink mod (its Url pointing at this PC), so the bot listens on the
    network but takes events only from the Mac's address (AGENT_URL's host).
    This PC's own mod is turned away then, so its game doesn't drive Ismo.
    With PLAY_ON=pc: localhost only, as before.
    """
    if not AGENT_URL:
        return "127.0.0.1", {"127.0.0.1"}
    import socket
    from urllib.parse import urlparse
    host = urlparse(AGENT_URL).hostname or ""
    try:
        mac_ip = socket.gethostbyname(host)
    except OSError as e:
        print(f"[DEBUG] Can't resolve the Mac ({host}) for game events: {e}")
        mac_ip = host
    return os.environ.get("GAME_BIND", "0.0.0.0"), {mac_ip}

def start_game_server():
    """HTTP endpoint for the Void Crew mod's game events (started once)."""
    global _game_server_started
    if _game_server_started:
        return
    _game_server_started = True
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    bind, allowed = game_event_source()
    refused = set()   # senders already logged as refused

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            sender = self.client_address[0]
            if sender not in allowed:
                if sender not in refused:
                    refused.add(sender)
                    print(f"[DEBUG] Ignoring game events from {sender} (Ismo plays on {PLAY_ON.upper()})")
                self.send_response(403)
                self.end_headers()
                return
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
        server = ThreadingHTTPServer((bind, GAME_PORT), Handler)
    except OSError as e:
        print(f"[DEBUG] Void Crew link disabled, port {GAME_PORT} busy: {e}")
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[DEBUG] Void Crew link listening on {bind}:{GAME_PORT}, events from {', '.join(sorted(allowed))}")

# --- 7. DISCORD EVENTS ---
@bot.event
async def on_ready():
    print(f'Logged in as {bot.user}')
    # Start the transcript dispatch worker in the background
    threading.Thread(target=process_audio, daemon=True).start()
    threading.Thread(target=dave_watchdog, daemon=True).start()
    threading.Thread(target=banter_loop, daemon=True).start()
    threading.Thread(target=auto_dj_loop, daemon=True).start()
    start_game_server()
    if not AGENT_URL:
        try:
            agent.start()
        except OSError as e:
            print(f"[AGENT] Not started, port busy: {e}")
    await auto_join()


# Ismo joins a call on his own: at startup, and when someone enters voice while
# he's out. AUTO_JOIN=0 in .env leaves it to /join. After /leave he stays out
# until /join.
AUTO_JOIN = os.environ.get("AUTO_JOIN", "1") != "0"
_auto_join_off = False
_auto_join_lock = asyncio.Lock()


def _busiest_voice_channel():
    best, best_n = None, 0
    for guild in bot.guilds:
        for ch in guild.voice_channels:
            # voice_states is filled even without the members intent (ch.members isn't)
            n = sum(1 for uid in ch.voice_states if uid != bot.user.id)
            if n > best_n:
                best, best_n = ch, n
    return best


async def auto_join(channel=None):
    if not AUTO_JOIN or _auto_join_off:
        return
    async with _auto_join_lock:
        vc = current_voice_client
        if vc is not None and vc.is_connected():
            return
        channel = channel or _busiest_voice_channel()
        if channel is None:
            print("[DEBUG] Auto-join: nobody in voice, waiting")
            return
        print(f"[DEBUG] Auto-join: '{channel.name}'")
        error = await connect_and_listen(channel)
        if error:
            print(f"[DEBUG] Auto-join failed: {error}")
        elif GREETING_FILES:
            greeting_file = random.choice(GREETING_FILES)
            if os.path.exists(greeting_file):
                queue_audio(greeting_file)


@bot.event
async def on_voice_state_update(member, before, after):
    if member.bot or after.channel is None or before.channel == after.channel:
        return
    await auto_join(after.channel)


async def drop_stale_voice(guild):
    """Disconnects and forgets any voice client still registered for the guild."""
    old = guild.voice_client
    if old is None:
        return
    print("[DEBUG] Dropping the old voice connection first...")
    try:
        old.stop_recording()
    except Exception:
        pass
    try:
        await asyncio.wait_for(old.disconnect(force=True), 8.0)
    except Exception as e:
        print(f"[DEBUG] Old voice disconnect: {type(e).__name__}: {e}")
    for _ in range(25):
        if guild.voice_client is None:
            return
        await asyncio.sleep(0.2)
    try:
        old.cleanup()        # still registered: remove it by hand
    except Exception as e:
        print(f"[DEBUG] Old voice cleanup: {type(e).__name__}: {e}")
    print(f"[DEBUG] Old voice connection {'gone' if guild.voice_client is None else 'STILL registered'}")


async def connect_and_listen(channel):
    """Joins the voice channel and starts the sink. Returns an error message, or None."""
    global current_voice_client, listening
    print(f"[DEBUG] Connecting to voice '{channel.name}' (id={channel.id}) in guild '{channel.guild.name}'...")
    for attempt in range(2):
        # A half-dead old connection still registered for this guild makes
        # connect() fail with "Already connected": clear it out first.
        await drop_stale_voice(channel.guild)
        try:
            current_voice_client = await channel.connect(timeout=30.0, reconnect=True)
            break
        except discord.ClientException as e:
            print(f"[DEBUG] channel.connect() FAILED: {e} (attempt {attempt + 1})")
            if attempt:
                return "En paassyt voiceen (connect failed)"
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
    global _auto_join_off
    _auto_join_off = False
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
    global current_voice_client, listening, _auto_join_off
    _auto_join_off = True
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
