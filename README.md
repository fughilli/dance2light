# dance2light

This is the configuration for the Fug Studio render box. The box runs a body-tracking light and music show: two Kinects watch the dance floor, and the box tracks everyone's pose. Pointing, contact and twirls drive Splanc LED fixtures and a generative score.

<p align="center">
  <img src="docs/tv_cameras.png" width="48%" alt="TV preview: both Kinect views with IR insets">
  <img src="docs/tv_timing.png" width="48%" alt="TV preview: pipeline timing, latency and frame rates">
</p>

*The preview on the portrait TV. Top half: both Kinect views with skeleton overlays and IR insets, and the floor area outlined in yellow. Bottom half: per-stage pipeline timing, latency and frame rates.*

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
                                   │ features :9104
                                   ▼
                              show_music ──USB──▶ PartyBox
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
| `show/` | Runtime scripts installed in `/var/lib/ci-sensing`: the `py` wrapper, `support_units.sh` (lamp console, lighthouse) and `show_engage.sh` (lights and music) |
| `bench/` | Pose and OSC benchmarks |

## Deploying

- **NixOS config.** Run `./deploy.sh [host]`. The flake takes [sbc-deploy](https://github.com/fughilli/sbc-deploy) as a local `path:` input. To build elsewhere, point it at your own checkout.
- **Python.** The Python code runs from venvs in `/var/lib/ci-sensing`: `venv` for pose and lights, `venv-music` for audio.
- **Runtime scripts.** Copy them into `/var/lib/ci-sensing`.
- **After a power loss.** Run `show/support_units.sh`, then `show/show_engage.sh`.
- **To stop the show.** Run `systemctl stop hand-demo fixture-music`.

## Not included

- **Secrets:** SSH private keys, the Tailscale auth key and the Wi-Fi credentials. Only the deploy key's public half is here.
- **Recordings and survey captures.**
- **Per-site calibration results** (`demo/calib*`, `lh_calibration_*.json`). These live on the box.
