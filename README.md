# dance2light

This is the configuration for the Fug Studio render box. The box runs a body-tracking light and music show: two Kinects watch the dance floor, and the box tracks everyone's pose. Pointing, contact and twirls drive Splanc LED fixtures and a generative score.

<p align="center">
  <img src="docs/tv_cameras.png" width="48%" alt="TV preview: both Kinect views with IR insets">
  <img src="docs/tv_timing.png" width="48%" alt="TV preview: pipeline timing, latency and frame rates">
</p>

*The preview on the portrait TV. Top: both Kinect views with their IR insets; tracked people get skeletons drawn over them. Bottom: per-stage pipeline timing, latency and frame rates.*

## Hardware

| Part | Role |
|---|---|
| **Render box**: i7-6800K, RTX 4090, Intel AX200 Wi-Fi, NixOS | Capture, GPU pose, show logic, audio |
| **2× Kinect v2** (A, B), USB 3 | Depth and IR. Pose runs on IR only, which works in the dark studio. |
| **SteamVR lighthouses**, a Watchman dongle and a Vive stylus | Put the Kinects and fixtures into one world frame, and give the stylus "flashlight" its pose |
| **JBL PartyBox**, USB audio (48 kHz) | Music output |
| **MIDI Fighter Twister** | Fallback mode knob and master gain |
| **Portrait TV** on the 4090's HDMI | Live preview: IR image, skeletons, show state |

### Splanc fixtures

All fixtures are on the studio Wi-Fi and take OSC on udp/9000.

| Fixture | Hardware | Notes |
|---|---|---|
| PixieLamp2 | ESP32-P4 lamp with a lighthouse receiver | Tracks its own pose in the lighthouse frame. Local tools reach it through `lh_world` (udp/9200). |
| BigLamp | ESP32-P4 lamp, firmware 1.17.0 | 4096 B effect bytecode cap |
| FugWidget | ESP32-C6 SuperMini, 500 LEDs | 4 KiB cap. Its OSC must be paced. |
| Cube | `splanc-player` | Allows larger effects |
| CampTherapy | ESP32-P4 lamp | |

## How the integration works

```
Kinect A/B ──kinect-bridge──▶ /run/kinect/{A,B}.shm
                                   │
                            pose-service (RTMW, TensorRT, IR)
                                   │ OSC :9100 / :9102
                                   ▼
lighthouses ─lh_world─▶ :9103 ─▶ hand_demo ──OSC uniforms :9000──▶ Splanc fixtures
                                   │ features :9104          │ rays :9107
                                   ▼                         ▼
                              show_music ──USB──▶ PartyBox  searchlights ──OSC 224.0.0.1:8888──▶ searchlights
```

### Lights

- **Effects run on the fixtures.** Each fixture runs a shader-like effect written in Splanc's effect language (`calib/*.fx`). Each effect is compiled to VM bytecode and deployed to its player.
- **`hand_demo` drives the effects.** It streams each person's arm rays, palms and glow pool to the fixtures as uniforms, in the fixture's own map frame. The fixture shades its LEDs from those uniforms.
- **Colours.** Each arm gets its own colour: arm 2 is arm 1 with its channels rotated. Hue-preserving tone mapping keeps stacked beams from washing out to white.
- **Pulse.** Only a full twirl triggers the pulse effect.

### Music

- **Engine.** `audio/show_music.py` is built on pytheory.
- **Chords.** Hand and foot contacts between people advance a I–vi–IV–V progression.
- **Mode.** The mode comes from whichever fixture most arms are pointing at: PixieLamp2 dorian, BigLamp aeolian, FugWidget mixolydian, Cube lydian.
- **Voices.** Pointing plays piano trills. When a person's two arms point at two different fixtures, a second counterpoint voice is added. The whole scene has at most two voices.

### Searchlights

`calib/searchlights.py` points [Project Flashlight](https://github.com/robgaunt/flashlight)'s motorised searchlights where you point.

- **Gesture.** Visibility is the gesture: once the camera has seen a person's torso (shoulders and hips) and both hands for 1 s (`--debounce`, so passers-by don't trigger it), each light follows one of their arms' shoulder→wrist direction: its `"arm"` (`"left"`/`"right"`) in the config, or if unset the lights alternate left, right (`--mode split`, the default). `--mode both` instead sends every light along the two arms averaged; `--mode any` is like both but one hand will do. There's no elevation or parallel-arms test; aims past a light's range hold it at the limit. A hand that drops out holds its light where it was. When nobody is visible the lights release (0.8 s) and then park straight up (2 s). `hand_demo.py` must run with `--point-chord`.
- **One driver.** Whoever points first keeps the lights until they stop for 0.8 s.
- **Idle.** When nobody is pointing, nothing is sent, so the lights hold their position and TouchOSC can take over.
- **OSC.** It sends `/<light>/raw_azimuth` and `/<light>/raw_elevation` (0..1) to 224.0.0.1:8888. `--osc host:port` sends unicast instead. `--mcast-if <local IP>` picks the network interface.
- **Input.** `hand_demo.py` publishes every pointing arm on udp/9107 (`--rays`). The rays are in the room frame W when a lighthouse fit exists. Otherwise they are in the Kinect frame, and the bridge learns "up" from people's torsos.
- **Aim.** By default the beams run parallel to your arm. With `--dome H` and each light's position (`"pos"`, metres in W), the beams converge where your ray crosses height H.
- **Limits.** The light controller's TouchOSC limits (`elevation_limit`, `azimuth_*_limit`) are the safety limits: it scales raw 0..1 into them, so `searchlights.py` doesn't clamp angles by default (only raw to 0..1). Set those limits before calibrating, since they change the raw mapping. `--el-min`/`--el-max` remain as optional extra clamps. The aim is smoothed (`--tau`) and slew-limited (`--slew`, 90°/s).
- **Parking.** With nobody pointing for 2 s (`--home-after`), every light goes straight up, keeping its azimuth (`--home up`). `--home-after 0` sends nothing instead, so TouchOSC can take over.
- **Lights and network.** Two lights, `1` and `2`. Multicast to 224.0.0.1:8888 works on the venue network; the controller is also at 192.168.207.31 for unicast (`--osc 192.168.207.31:8888`). The venue router hands out DHCP; for a fixed address use one above 192.168.207.133.

To set up on site:

1. Run `bench/flashlight_listen.py` on the lights' network to check that the OSC arrives.
2. Run `searchlights.py --measure` to see the pointing azimuth and elevation live.
3. Run `searchlights.py --lights 1,2 --calibrate`. It moves each light twice in azimuth and twice in elevation. Each time, point at the beam high in the sky and press Enter. It fits each light's heading and scale and writes them to `/var/lib/ci-sensing/demo/searchlights.json`.
4. Run `show/searchlights_engage.sh --lights 1,2`. To stop, run `systemctl stop searchlights`.

**Browser preview.** `calib/searchlight_preview.py` serves a page at `http://<box>:8090/`.
- **Beams:** it draws each light's beam from the same OSC the lights receive, with the motors simulated. Speed and acceleration are sliders; the yaw defaults (48°/s, 100°/s²) fit Neal's "about 8 s for 360°", and pitch is faster (200°/s, 600°/s²; Neal: elevation is much faster).
- **Live people:** anyone the Kinect sees is drawn, from `hand_demo.py`'s rays on udp/9108.
- **Virtual person:** you point their arms by dragging. Their rays go to the real `searchlights.py`, which merges them with the Kinect's people.
- **On the box:** if the page shows no OSC, run `searchlights.py` with `--osc 224.0.0.1:8888,127.0.0.1:8888`, because the firewall may drop multicast looped back to the same machine.
- **Without the lights:** run `searchlights.py --osc 127.0.0.1:8888` and `searchlight_preview.py --no-multicast`. Nothing then goes out on the network.
- **Speed limits:** the flashlight repo specifies no motor speeds or accelerations; those are set in each Roboteq controller's own memory.

### Calibration

1. **Map the LEDs.** Deploy `gray_survey.fx` to the fixture. It blinks each LED's index as a Gray code. `survey_runner.py` decodes the blinks from the Kinect depth and IR images.
2. **Place each fixture.** The fixture's map, exported from Splanc, is registered to the surveyed points with a RANSAC fit. `fixture_pnp.py` does a pixel-only fit for fixtures outside the depth view.
3. **Join the frames.** `lh_world.py` and `solve_kinect_world.py` tie both Kinects and every fixture to the lighthouse world frame.

## Layout

| Path | Contents |
|---|---|
| `flake.nix`, `nix/` | NixOS system: NVIDIA, Kinect udev and USB, nix-ld for pip CUDA wheels, Tailscale. Also the `kinect-bridge-A/B`, `pose-service` and `tv-preview` services. |
| `deploy.sh` | Evaluates on a Mac, builds on the box, activates with `test`, checks SSH, then sets the boot default |
| `capture/` | libfreenect2 → shared-memory bridge (C++) |
| `pose/` | GPU pose service |
| `calib/` | Show logic (`hand_demo.py`), fixture effects (`*.fx`), survey and registration tools, TV preview |
| `audio/` | Music engines. `show_music.py` is current; the others are earlier versions. |
| `show/` | Runtime scripts installed in `/var/lib/ci-sensing`: the `py` wrapper, `support_units.sh` (lamp console, lighthouse), `show_engage.sh` (lights and music) and `searchlights_engage.sh` |
| `bench/` | Pose and OSC benchmarks; `flashlight_listen.py` prints the searchlight OSC on the network |

## Deploying

- **NixOS config.** Run `./deploy.sh [host]`. The flake takes [sbc-deploy](https://github.com/fughilli/sbc-deploy) as a local `path:` input. To build elsewhere, point it at your own checkout.
- **Python.** The Python code runs from venvs in `/var/lib/ci-sensing`: `venv` for pose and lights, `venv-music` for audio.
- **Runtime scripts.** Copy them into `/var/lib/ci-sensing`.
- **After a power loss.** Run `show/support_units.sh`, then `show/show_engage.sh`.
- **To stop the show.** Run `systemctl stop hand-demo fixture-music`.

### Searchlights on tricksterplayer (field box)

searchlights1 (formerly tricksterplayer) and searchlights2 (Ryzen 5 3500U mini PCs, no NVIDIA) each run the whole searchlight pipeline on its own and starts it at power-on. The Kinect plugs into the laptop; depth is decoded on the Vega iGPU (OpenCL) and pose runs on the CPU (DWPose-s, ~12 fps).

- **Install or update.** From this repo: `rsync -a --exclude .git ./ root@tricksterplayer:/root/dance2light/`, then on the box `bash /root/dance2light/deploy/tricksterplayer/install.sh`. It builds the bridge and Python env with Nix, installs the `d2l-*` units (Kinect bridge, USB guard, pose, hand_demo, searchlights, preview) under `/etc/systemd/system.control` so the trickster's NixOS config stays untouched, masks the trickster's `sbc-tdplayer` and `td-camfeed`, and adds the `d2l-lights` wired connection. Safe to re-run.
- **Pages.** `http://searchlights1/` and `http://searchlights2/` (port 80; tailnet, or the box's LAN address). `/` is the status page (view-only: 3D preview, camera and detector view, a summary of the settings; stacks vertically on phones). `/settings` has live tuning (elevation offset, per-light yaw offset, Flip yaw, Swap lights; applied at once, saved by searchlights.py in `searchlights_tune.json`) and the network and light settings (controller IP, port, multicast group, OSC addresses, each light's arm/heading/spans), which **Save & restart searchlights** validates, writes (keeping a `.bak`) and applies.
- **Network.** Ethernet to Neal's Linksys (DHCP; no default route through it). OSC goes out as multicast 224.0.0.1:8888 and unicast to the controller at 192.168.207.31. The Wi-Fi (BigVibes) stays up for the internet and Tailscale, for fixes in the field.
- **Login.** `/settings` and everything that changes the lights (Save, live tuning, the status page's virtual person) need a login; the status page is open to view. The login is stored only on each box, as a salted hash in `/var/lib/ci-sensing/demo/auth.json` (root-only); set or change it with `echo PASSWORD | venv/bin/python calib/searchlight_preview.py --set-login USER`. Not in this repo.
- **Addresses.** On the lights' network each box has a fixed address (`LAN_IP`): searchlights1 192.168.207.141, searchlights2 192.168.207.142. The pages are on port 80 at that address, the box's Wi-Fi address, and the tailnet.
- **Setup access point (like WLED).** If a box can't join a known Wi-Fi for a minute, it starts its own network, `searchlights1-setup` / `searchlights2-setup` (WPA2; the password is in `/var/lib/ci-sensing/demo/ap.psk`). It's a captive portal: a phone that joins gets the login and settings page popped up (http://192.168.4.1/). Every 5 minutes with nobody connected it looks for the known networks again. The radio can't do both at once, so the box is off the tailnet while the AP is up. `AP=0` at install skips it.
- **Two controllers (Napa: two trailers).** searchlights1 drives lights 1, 2 (controller 192.168.207.31); searchlights2 drives lights 3, 4 (192.168.207.32). Each box sends only its own lights' addresses, multicast plus unicast to its trailer's controller (`/var/lib/ci-sensing/demo/searchlights.env`). Install the second with `HWFIX=1 D2L_HOSTNAME=searchlights2 LIGHTS=3,4 CONTROLLER=192.168.207.32 bash install.sh`. `HWFIX=1` adds the boot fixups a box installed from sbc-deploy's amd64 USB needs (`hwfix.sh`: full linux-firmware, amdgpu despite `nomodeset`, its own hostname).
- **OSC endpoints.** `"endpoints": "direct"` in the light config uses Neal's direct addresses: `/<n>/raw_azimuth_direct180` (0 = 90° counter-clockwise, 0.5 = heading, 1 = 90° clockwise) and `/<n>/raw_elevation_direct` (0 = horizontal, 0.5 = vertical, 1 = over the top; not rescaled by TouchOSC's lower limit). Without it, the original `raw_azimuth` (0..1 = −180..+180°) and `raw_elevation` (scaled into TouchOSC's limits) are used.
- **Light config.** `/var/lib/ci-sensing/demo/searchlights.json`. Yaw defaults to raw 0..1 = −180..+180° (`az_span` 360), elevation 0..1 = 0..90°. The default is uncalibrated: light 1 follows the left arm, light 2 the right. Calibrate on site with `searchlights.py --calibrate` and set `"arm"` per light to match where they stand.
- **Control.** `systemctl restart d2l.target`, `systemctl stop d2l.target`; logs with `journalctl -u d2l-searchlights -f` (or `d2l-kinect`, `d2l-pose`, …).
- **Kinect drops out.** `d2l-kinect-guard` watches for the AMD USB port wedging (kernel `error -71`) and resets that xHCI controller; the bridge reopens the Kinect by itself. If it still doesn't come back, unplug the Kinect's power and USB for 10 s.
- **Back to the trickster.** `rm -r /etc/systemd/system.control && systemctl daemon-reload && reboot`, and `nmcli connection delete d2l-lights`.

## Not included

- **Secrets:** SSH private keys, the Tailscale auth key and the Wi-Fi credentials. Only the deploy key's public half is here.
- **Recordings and survey captures.**
- **Per-site calibration results** (`demo/calib*`, `lh_calibration_*.json`). These live on the box.
