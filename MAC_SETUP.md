# Ismo's Void Crew AI on a Mac (CrossOver / Whisky)

The Discord bot keeps running on the Windows PC. The Mac runs Void Crew (under
Wine) with a second Steam account, the IsmoLink mod, and the **agent**, which
moves that character. Voice commands go: Discord → bot (Windows) → agent (Mac) → game.

```
Windows PC                         Mac
┌──────────────┐  "goto helm"   ┌──────────────┐  keys/mouse   ┌─────────────────┐
│ ismo.py (bot)│ ─────────────► │  agent.py    │ ────────────► │ Void Crew (Wine) │
└──────────────┘ Tailscale:8766 │              │ ◄──────────── │  + IsmoLink mod  │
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
   Url =
   AgentUrl = http://127.0.0.1:8766/telemetry
   ```
   `Url` empty: the Windows PC's mod already reports ship events to the bot; two
   reports would make Ismo say things twice.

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

## 3. Connect the two computers with Tailscale

The PC and the Mac usually aren't on the same network (for example the PC on a
phone's USB tethering and the Mac on the phone's Wi-Fi hotspot, which are separate
networks). Tailscale gives both a private address that works across any networks and
doesn't change when the phone or Wi-Fi does.

1. Install Tailscale on both:
   - **Windows:** `winget install --id Tailscale.Tailscale -e`, or https://tailscale.com/download/windows
   - **Mac:** https://tailscale.com/download/mac (or the App Store)
2. Sign in on both with the **same account**. Both now show in the Tailscale menu
   with a `100.x.y.z` address.
3. On the Mac, copy its address from the Tailscale menu bar icon (click the Mac's name
   to copy it), or in a Mac terminal: `tailscale ip -4`.
4. With the Mac's agent running (step 2), check from the Windows PC that it answers.
   It should print JSON:
   ```powershell
   curl.exe http://100.x.y.z:8766/status
   ```

In the Windows PC's `.env` add:

```ini
AGENT_URL=http://100.x.y.z:8766
AGENT_TOKEN=pick-a-long-random-password
```

(the Mac's Tailscale address, same token as on the Mac) and restart the bot. With
`AGENT_URL` set the bot doesn't start its own agent: voice commands now move the
**Mac's** character, not yours. Remove the line to go back.

Tailscale must be running and signed in on both computers whenever the bot should
control the Mac: turn on *Run at startup* / *Launch at login* in its settings on both.

Without Tailscale, the Mac's ordinary IP (System Settings → Wi-Fi → *Details*) works
only when both computers are on the same network.

## 4. First run

1. Mac: start Void Crew, join the same game as the Windows PC, get on the ship.
2. Mac: start `python agent.py`. It prints `Nav graph for 'PlayerShip': ... waypoints`:
   the ship map learned on the Windows PC came with the repo.
3. Keep the game in front on the Mac (the agent only sends input while it is).
4. Say "Ismo mee pilotiksi". The first goto turns the view right and back once to
   measure the Mac's mouse sensitivity.

The map, sit spots and blocked spots live in `nav/<ship>/`. Walking around on the
Mac adds to the Mac's copy; commit and pull to share between the computers.

## Troubleshooting

- **`ohitettu: 'Void Crew' ei ole edessä`**: the agent doesn't think the game is in
  front. Look at the front app's name in the menu bar while the game is focused and set
  it in the Mac `.env`, e.g. `MOVE_WINDOW=wine64-preloader`.
- **Character doesn't move, log says it did**: Accessibility permission missing, or
  granted to a different app than the one running `agent.py`.
- **Camera doesn't turn** (calibration fails "hiiri ei kääntänyt kameraa"): Wine isn't
  passing the mouse deltas. In CrossOver/Whisky settings try toggling *mouse capture* /
  "Capture mouse in full screen", and run the game full screen.
- **Bot says `agentti ei vastaa`**: wrong IP in `AGENT_URL`, Tailscale not running or
  signed out on one of the computers, Mac firewall blocked Python, or the agent isn't
  running. From Windows: `curl.exe http://100.x.y.z:8766/status` should return JSON.
  `tailscale ping <mac-name>` checks the Tailscale link itself.
- **`wrong or missing AGENT_TOKEN`**: the token differs between the two `.env` files.
- **No telemetry** (`ei telemetriaa`): the mod isn't loaded (check `LogOutput.log`, the
  `winhttp` override), or `AgentUrl` in its config is wrong.
