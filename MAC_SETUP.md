# Ismo's Void Crew AI on a Mac (CrossOver / Whisky)

The Discord bot keeps running on the Windows PC. The Mac runs Void Crew (under
Wine) with a second Steam account, the IsmoLink mod, and the **agent**, which
moves that character. Voice commands go: Discord → bot (Windows) → agent (Mac) → game.

```
Windows PC                         Mac
┌──────────────┐  "goto helm"   ┌──────────────┐  keys/mouse   ┌─────────────────┐
│ ismo.py (bot)│ ─────────────► │  agent.py    │ ────────────► │ Void Crew (Wine) │
└──────────────┘   LAN :8766    │              │ ◄──────────── │  + IsmoLink mod  │
                                └──────────────┘  telemetry    └─────────────────┘
                                                   localhost
```

## 1. Mod into the Mac game

1. Download **BepInEx 5.4.23.x, Windows x64** (`BepInEx_win_x64_5.4.23.x.zip`) from
   https://github.com/BepInEx/BepInEx/releases. Use the *Windows* build: the game is a
   Windows program even under Wine.
2. Find the game folder inside the bottle: in CrossOver/Whisky open the bottle's
   C: drive → `Program Files (x86)/Steam/steamapps/common/Void Crew`.
3. Extract the zip there, so that `winhttp.dll`, `doorstop_config.ini` and the
   `BepInEx` folder sit next to `Void Crew.exe`.
4. Tell Wine to load BepInEx's `winhttp.dll`:
   - **CrossOver:** bottle → *Wine Configuration* → *Libraries* → type `winhttp` →
     *Add* → *Edit* → **Native then Builtin**.
   - **Whisky:** bottle → *Wine Configuration* → same *Libraries* steps.
5. Start Void Crew once and quit. `BepInEx/plugins` and `BepInEx/config` now exist.
6. Copy `voidcrew_mod/release/IsmoLink.dll` from this repo into `BepInEx/plugins/`.
7. Start the game once more, quit, then edit `BepInEx/config/ismo.voidcrew.link.cfg`:
   ```ini
   Url = http://192.168.32.64:8765/event
   AgentUrl = http://127.0.0.1:8766/telemetry
   ```
   `Url` is the Windows PC's local address (the bot): Ismo reacts to, and picks
   music for, the game he plays in. With `PLAY_ON=mac` the bot takes game events only
   from the Mac (the host in `AGENT_URL`) and ignores the Windows PC's own mod, so
   nothing is said twice. Find the PC's address with `ipconfig` (IPv4 Address).

Check: `BepInEx/LogOutput.log` has the line `Ismo Link loaded`.

## 2. Agent on the Mac

```bash
git clone https://github.com/erkka8742/ismoAI.git
cd ismoAI
git checkout feature/voice-movement
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-agent.txt
```

Create `.env` in the repo folder:

```ini
AGENT_BIND=0.0.0.0
AGENT_TOKEN=pick-a-long-random-password
```

Run it:

```bash
source .venv/bin/activate
python agent.py
```

The first run asks for permissions. Allow them for the app you run it from
(Terminal, iTerm, VS Code…) in **System Settings → Privacy & Security**:

- **Accessibility**: needed to press keys and move the mouse in the game.
- **Input Monitoring**: lets recordings see which keys you press (optional).
- **Screen Recording**: lets it read window titles to check the game is in front
  (optional; without it, it checks the front app's name instead).
- **Incoming connections** (firewall prompt): allow, so the Windows bot can reach it.

Restart the terminal app after granting Accessibility.

## 3. Connect the two computers

Both computers must be on the same network (same router or Wi-Fi).

1. On the Mac, find its local address: System Settings → Wi-Fi → *Details*, or in a
   Mac terminal: `ipconfig getifaddr en0`. It looks like `192.168.1.20`.
2. With the Mac's agent running (step 2), check from the Windows PC that it answers.
   It should print JSON:
   ```powershell
   curl.exe http://192.168.1.20:8766/status
   ```

In the Windows PC's `.env` add:

```ini
AGENT_URL=http://192.168.1.20:8766
AGENT_TOKEN=pick-a-long-random-password
```

(the Mac's local address, same token as on the Mac) and restart the bot.

The Mac's mod sends game events to the bot on port 8765, so Windows Firewall must let
them in. In an **administrator** PowerShell on the Windows PC (only the Mac's address
is allowed):

```powershell
New-NetFirewallRule -DisplayName "Ismo game events from Mac" -Direction Inbound -Protocol TCP -LocalPort 8765 -RemoteAddress 192.168.32.204 -Action Allow -Profile Any
```

At startup the bot prints `Void Crew link listening on 0.0.0.0:8765, events from
192.168.32.204`, and `Void Crew mod connected` once the Mac's game sends its first event.

The router can hand the Mac a new address later. To keep it fixed, reserve the
Mac's address in the router's DHCP settings.

### Switching between Mac and PC

One line in the Windows PC's `.env` picks which computer plays:

```ini
PLAY_ON=mac   # voice commands move the Mac's character (needs AGENT_URL)
PLAY_ON=pc    # the bot runs its own agent and moves the character on this PC
```

Change it and restart the bot. `AGENT_URL` can stay in `.env` either way; it's
only used with `PLAY_ON=mac`. The bot prints `[AGENT] Playing on MAC` or
`[AGENT] Playing on PC` at startup. Without the line it defaults to `mac`.

## 4. First run

1. Mac: start Void Crew, join the same game as the Windows PC, get on the ship.
2. Mac: start `python agent.py`. It prints `Nav graph for 'PlayerShip': ... waypoints`:
   the ship map learned on the Windows PC came with the repo.
3. Keep the game in front on the Mac (the agent only sends input while it is).
4. Say something like "Ismo mee pilotiksi". The first goto turns the view right and back once to
   measure the Mac's mouse sensitivity.

The map, sit spots and blocked spots live in `nav/<ship>/`. Walking around on the
Mac adds to the Mac's copy; commit and pull to share between the computers.

## 5. Teaching the hub (lobby)

The hub has no posts to sit at, so you teach it places by name. Needs the updated
`IsmoLink.dll` from this repo on the Mac (step 1.6 again): older versions send
nothing while in the hub.

1. **Walk around the hub yourself.** The agent learns the walkways from your walking,
   the same way it learned the ship (saved in `nav/Hub/`).
2. **Save the few places.** With the bot (or `agent.py`) running, stand on the spot in
   the game, look at what Ismo should face (a terminal, the hologram…), and run on the
   game's computer:
   ```
   python agent.py --save-place terminaali
   ```
   Running it again with the same name moves the place. Places are kept in
   `nav/Hub/places.json` (they work on the ship too, in `nav/<ship>/places.json`).
3. **Ask him in your own words:** "Ismo, käy terminaalilla", "Ismo, mee tykin taakse".
   There are no fixed command words: whenever a sentence names Ismo and the game is
   running, the decision model gets the actions possible right now (the ship's posts on
   the ship, the saved places in the hub, plus walking, turning, jumping, standing up,
   recording) and picks one, or none if you're just talking to him.
   **"Ismo seis"** is the exception: it stops him at once, without asking the model.

Commit `nav/Hub/` to share the hub map between the computers.

## 6. Idle life

When Ismo has had no task for 25 seconds, the agent lets him live a little: he
strolls (walks, never runs) to random spots 3–12 m away on the learned map, looks
around, and plays emotes. About three in four emotes are a random pick from the
character's emote wheel, the rest the default emote. Any voice command interrupts it.
After **"Ismo seis"** he stands still for 2 minutes. He stays put while seated at a
post, carrying something, at a terminal, in space, while the game isn't in front, or
while someone walks the character by hand.

Settings in the Mac's `.env`:

```ini
IDLE=0              # turn idle life off
IDLE_AFTER_S=25     # seconds without a task before he starts
EMOTE_KEY=v         # the game's emote key (Controls: "Salute"), if you rebound it
EMOTE_WHEEL_PX=220  # how far the cursor moves out to pick a wheel emote
```

The agent prints `[AGENT] Idle: wander/emote/look ...` for each thing he does. If wheel
emotes never play (only the default one does), raise `EMOTE_WHEEL_PX`.

## Troubleshooting

- **`ohitettu: 'Void Crew' ei ole edessä`**: the agent doesn't think the game is in
  front. Look at the front app's name in the menu bar while the game is focused and set
  it in the Mac `.env`, e.g. `MOVE_WINDOW=wine64-preloader`.
- **Character doesn't move, log says it did**: Accessibility permission missing, or
  granted to a different app than the one running `agent.py`.
- **Camera doesn't turn** (calibration fails "hiiri ei kääntänyt kameraa"): Wine isn't
  passing the mouse deltas. In CrossOver/Whisky settings try toggling *mouse capture* /
  "Capture mouse in full screen", and run the game full screen.
- **Bot says `agentti ei vastaa`**: wrong IP in `AGENT_URL` (the Mac's address may have
  changed), the computers aren't on the same network, Mac firewall blocked Python, or
  the agent isn't running. From Windows: `curl.exe http://192.168.1.20:8766/status`
  should return JSON.
- **`wrong or missing AGENT_TOKEN`**: the token differs between the two `.env` files.
- **No telemetry** (`ei telemetriaa`): the mod isn't loaded (check `LogOutput.log`, the
  `winhttp` override), or `AgentUrl` in its config is wrong.
