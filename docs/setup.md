# Setup

This page describes how to install rigby and use it in other applications. The settings in the window are described in [Effects](effects.md).

## Requirements

- Linux with X11 or XWayland.
- The v4l2loopback kernel module, which is the `v4l2loopback-dkms` package on Ubuntu and Debian.
- PipeWire or PulseAudio.
- A system tray. GNOME requires an AppIndicator extension.
- The XDG Desktop Portal and `xdg-utils`.
- Zig 0.17.1 and [just](https://github.com/casey/just), to build rigby.

An NVIDIA GPU with the proprietary driver is optional. Without one, the background effects run on the CPU at a lower frame rate.

## Installing

```sh
just loopback
just install
```

`just loopback` creates the virtual camera at `/dev/video10`. It requires sudo. Close the applications that use a loopback device before you run it. If another file in `/etc/modprobe.d/` also contains options for v4l2loopback, remove it.

`just install` downloads the models, builds rigby and installs it in `~/.local/bin`. rigby then starts when you sign in.

## Using rigby in Applications

Click the icon in the system tray to open the window. rigby continues to run when you close it. The camera and the microphone are only used while an application uses rigby or while the window displays them.

Select rigby as the camera in the settings of each application. In Chrome, the setting is under Settings > Privacy and security > Site settings > Camera. In Firefox, you choose the camera for each site.

To use the microphone in all applications, click the gear button and enable **Default microphone**. The **Default speaker** setting does the same for the virtual speaker, which is available while noise removal is enabled for the speaker.

If you have more than one loopback device, rigby writes to the device named rigby. To use another device, set `output` in the `[camera]` table of `settings.toml`. The other loopback devices can be selected as the camera. For example, you can apply the effects to the output of OBS.

## Models

Some effects require a neural network. `just install` downloads all of them. You can also install and remove them in the Models tab of Settings.

| Model | Network | Licence | Description |
|---|---|---|---|
| Background | Robust Video Matting | GPL-3.0 | The background effects. |
| Face | MediaPipe Face Landmarker | Apache-2.0 | The face effects, the avatar and Only me. |
| Noise removal | DeepFilterNet3 | MIT or Apache-2.0 | A replacement for RNNoise, which is included in rigby. |
| Gestures | MediaPipe Gesture Recognizer | Apache-2.0 | The gestures for reactions. |
| Echo cancellation | LocalVQE | Apache-2.0 | Echo cancellation for the microphone. |
| Voice isolation | VoxLock | Apache-2.0 | Voice isolation for the microphone. |
| Depth | Depth Anything V2 Small | Apache-2.0 | The Depth setting. It requires an NVIDIA GPU. |
| Hair and clothes | MediaPipe Selfie Segmenter | Apache-2.0 | The colours of the hair and the clothes. It requires an NVIDIA GPU. |
| Portrait | LivePortrait | MIT | The Portrait avatar. It requires an NVIDIA GPU. |
| Disguise | X-VC | MIT and the glm-4-voice License | The Disguise effect. It is a 5.0 GB download and requires an NVIDIA GPU. |

An effect is not displayed until its model is installed.

Disguise is Built with glm-4. The glm-4-voice License allows academic research without charge and requires registration with Zhipu AI for commercial use. The complete licence is in `licenses/glm-4-voice-license.txt`.

rigby also loads models from `/usr/local/share/rigby/models` and `/usr/share/rigby/models`.

## Updates

A release of rigby checks GitHub for a new version every six hours. The signature is verified before the update is installed. rigby restarts when the window is closed and no application is using it. A version that you build yourself is not updated.

## Files

| Path | Description |
|---|---|
| `~/.config/rigby/settings.toml` | The settings and the profiles. |
| `~/.local/share/rigby/models` | The installed models. |
| `~/.local/share/rigby/voices` | The recordings for Disguise. |

rigby uses `XDG_CONFIG_HOME` and `XDG_DATA_HOME` if they are set.

## Development

| Command | Description |
|---|---|
| `just run` | rigby is run from the repository. |
| `just ci` | The format is checked, and the tests are run. |
| `just lint` | The code is checked with `tigerstyle-lsp`. |
| `just device` | The tests that require a camera and `/dev/video10` are run. |
| `zig build test:gpu` | The tests that require an NVIDIA GPU are run. |
| `zig build bench:cpu` | The effects are timed on the CPU. |
| `uv run tools/benchmark.py` | rigby is compared with another virtual camera application. |
| `uv run tools/matting_eval.py` | The background effects are compared with the reference mattes. |

Run `just clips` and `just bench-devices` before `tools/benchmark.py`. Run `tools/matting_reference.py` before `tools/matting_eval.py`.

To publish a release, push a `vX.Y.Z` tag that matches the version in `build.zig.zon`. The release is signed with the `RELEASE_SIGNING_KEY` secret. Store a copy of the key outside GitHub, because an installed version only accepts updates that are signed with it.
