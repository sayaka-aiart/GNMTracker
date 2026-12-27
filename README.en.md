# GNM Tracker

[日本語](README.md) · [User guide (Japanese)](使い方.txt) · [Search parameters](parameters.html) · [CSV](parameters.csv) · [Build from source](docs/setup.md)

> **GNM Tracker is in beta and under active development.** Features and controls may change in future updates.

## Download for Windows (0.52.4 Beta)

**[⬇ Installer (recommended)](https://github.com/sayaka-aiart/GNMTracker/releases/download/v0.52.4/GNMTracker-0.52.4-Setup-x64.exe)** (EXE, 8.3 MB) · **[⬇ ZIP archive](https://github.com/sayaka-aiart/GNMTracker/releases/download/v0.52.4/GNMTracker-0.52.4-Windows-x64.zip)** (5.8 MB)

Requires Windows 11 x64 and an NVIDIA GPU. A fresh installation downloads about 5 GB. [Release notes and SHA-256 checksums](https://github.com/sayaka-aiart/GNMTracker/releases/tag/v0.52.4)

---

GNM Tracker follows one face in a webcam feed or video and sends expressions, gaze and head rotation to VTube Studio and VRM apps. It runs Google GNM on your PC to estimate 729 facial landmarks and 3D shape. An ordinary webcam is enough.

## What’s new in 0.52.4 Beta

The installer and first-run ZIP setup now support English and Japanese. A fresh installation starts with **Light · Edge** only. Compatible models from earlier versions remain available.

To use other modes, stop tracking and open **Video input → Models**.

- Enable **Minimum VRAM · Edge** without downloading anything. It uses the same files and saves GPU memory at the cost of latency.
- Download **Speed and Every frame · Edge** or **High accuracy · ViT-L** as needed. Installing High accuracy first also unlocks Speed and Every frame.

The app opens in the setup language unless you already saved a preference. Click **English** or **日本語** at the top right to switch languages, even while tracking.

Version 0.52 keeps a closed smile visible in VPOYO by limiting how far the center of the lips rises with the corners.

![GNM Tracker 0.52 tracking a face. Input and calibration are on the left, landmarks in the center, expression meters on the right and output settings along the bottom.](docs/tracking.png)

*1080p, 60 fps test video based on synthetic demo footage from Google LLC (GNM Team). The video layer is hidden and external output is off. The meters show one instant during playback.*

## Install on Windows

Use Windows 11 x64, an NVIDIA GPU with compute capability 7.5 or higher and a driver that supports CUDA 13. The test machine used a GeForce RTX 4070.

Download one of the following files from **Releases → v0.52.4 → Assets** on GitHub. The installer is recommended for first-time users. `Source code (zip)` contains the source files for developers.

| Package | How to install |
| --- | --- |
| `GNMTracker-0.52.4-Setup-x64.exe` | Choose **English**, review the GPU check and terms, then install in a dedicated folder. Launch from the Start menu. |
| `GNMTracker-0.52.4-Windows-x64.zip` | Extract everything into a new writable folder. Open `GNMTracker.exe`, choose **English**, read the notices under **View terms** and click **Start setup**. |

The binaries are unsigned. In the download folder, run the PowerShell command for your file. Compare the hash with the first 64 characters in the matching `.sha256` file.

```powershell
Get-FileHash -Algorithm SHA256 .\GNMTracker-0.52.4-Setup-x64.exe
Get-FileHash -Algorithm SHA256 .\GNMTracker-0.52.4-Windows-x64.zip
```

Both editions download the required models and libraries, verify SHA-256 hashes and build engines for your GPU. If Visual C++ x64 is missing, setup downloads it from Microsoft and requests administrator approval. Allow several minutes or more for conversion and preferably 20 GB of free space on the system drive.

Compatible versions reuse `%LOCALAPPDATA%\GNMTracker\shared`. Uninstalling leaves the shared files and user settings in place. [Downloads, terms and resuming setup](RUNTIME.en.md)

## Try a demo first

If the app opens in Japanese, click **English** at the top right of the main window.

1. Choose **Video input → Demo 1** and **Model → Light · Edge**, then press **Start tracking**. Watch the eye and mouth meters on the right.
2. Stop tracking, switch to your webcam and start again. Face forward, gently close your lips and press **Neutral** to register a neutral pose. Optionally close your eyes for **Eyes shut** and puff both cheeks for **Cheeks**.
3. Choose a destination under **Output**, configure the receiver and press **Start output**.

**Tracking 60 distinct frames per second** requires a camera delivering 60 fps. Set the tracking limit to 60 fps, leave **60 fps interpolation** off and check both **Input** and **Tracking**. If the input is slow, try more light and a shorter exposure. With a 30 fps camera, enabling interpolation inserts intermediate expressions for 60 updates per second.

## Connect an avatar app

| Output | Receiver setup |
| --- | --- |
| VTube Studio · Direct | Enable the VTS plugin API at `127.0.0.1:8001` and approve “GNM Tracker Direct” on first use. |
| VBridger · Enhanced / Standard | Start the iFacialMocap receiver in VBridger. The default is UDP `127.0.0.1:49983`. |
| VBridger + VTS · Hybrid | Connect VBridger to VTS and approve “GNM Tracker Corners” in VTS for additional brow, mouth corner, cheek and jaw inputs. |
| iFacialMocap · UDP | Use **Edit destination** to match the IPv4 address, port and format (v1 / v2) for up to two receivers. |
| VMC · VRM apps | Enable VMC Protocol in the receiving app and match the port and expression names. The default is UDP `127.0.0.1:39539`. |

### Match VTube Studio to the preview

- **Flip → Match preview** is the direct connection default. **Mirror** mirrors the head, tilt, gaze, winks, brows and mouth together. Horizontal gaze and head roll convert automatically. Override individual axes if your model moves the wrong way.
- Search or copy input names under **VTS inputs**. Assign them in the VTS model settings, for example `EyeRightX` → `ParamEyeBallX`. Use the L / R variants of `GNMBrowY`, `GNMBrowTilt` and `GNMBrowIn` for independent brows.
- **Eyes → Natural** handles blinks, squints and widening for each eye. Match the `EyeOpenLeft` / `EyeOpenRight` input range in VTS, either 0.165–0.565 (default) or 0–1.

### Use tongue, gaze and lip controls together in VPOYO

The preset combines gaze into four directions shared by both eyes, freeing four inputs for the tongue. Independent blinks, dimples and lip rolls remain available. The eyes cannot converge or look in different directions in this mode.

1. Select VMC input in VPOYO. Stop sending in GNM Tracker, then choose **VMC · VRM apps → Edit destination → Expression names → VPOYO · Shared gaze + 4 OpenXR tongue directions**. For gaze, try **Expressions only** and **Match preview** for mirroring.
2. In VPOYO, open **表情 → 表情の割り当てを編集** and map the eight inputs below. The labels follow **VPOYO 1.1.0's UI**, which swaps left and right relative to the VMC messages. Choose expressions that move both eyes on your model.

| Gaze input | Example for both eyes | Tongue input | Example tongue expression |
| --- | --- | --- | --- |
| `eyeLookOutLeft` | `EA_lookLeft` | `eyeLookInRight` | `GNMXRTongueLeft` |
| `eyeLookInLeft` | `EA_lookRight` | `eyeLookOutRight` | `GNMXRTongueRight` |
| `eyeLookUpLeft` | `EA_lookUp` | `eyeLookUpRight` | `GNMXRTongueUp` |
| `eyeLookDownLeft` | `EA_lookDown` | `eyeLookDownRight` | `GNMXRTongueDown` |

Leave `tongueOut`, `mouthDimpleLeft/Right` and `mouthRollUpper/Lower` on **自動** (Auto). Register a neutral pose with your tongue inside your mouth, then start sending. The four directions work with **OpenXR extras** off. Turning it on adds the remaining 18 channels. Restore the eight inputs to Auto when returning to standard output.

Both VPOYO presets preserve the two mouth corner values. As a smile deepens, the sender reduces simultaneous upper and lower lip shrugs (`mouthShrugUpper` and `mouthShrugLower`) by up to 72%. This adjustment fades out when you open or purse your lips, puff your cheeks or stick out your tongue. It applies only to VPOYO output.

The tracker uses the current tongue tip, lip positions and brightness inside the mouth to recover brief drops without looking ahead. Recovery lasts at most 230 ms after the last detection and resets when the mouth closes or the tracker loses the face.

**Other VRM apps** can use Perfect Sync, ARKit or standard VRM names. The head sends rotation with position set to zero. If the neck shrinks, disable bone position updates on the receiver. [VMC and legacy mappings](使い方.txt)

## Tune expressions and compare with iPhone

Under **Expression settings**, the 52 ARKit-compatible channels can be extended with 22 distinct channels from 68 OpenXR measurements and up to 65 of the 83 GNM-specific channels. Extra output is off by default. VTS supports up to 100 custom inputs in direct mode and 97 in combined mode. [Ranges and output destinations](parameters.html)

Choose an expression mapping method under **Mapper**.

| Method | How it works |
| --- | --- |
| Default | The default. Register a neutral pose to use corrections for eyes, brows, cheeks and mouth. |
| Bundled mapper | Choose **Apply bundled mapper** for 39 channels trained on seven recordings of one person. The other 13, including gaze, use standard tracking. The recordings are excluded. |
| Personal mapper | Train a mapping from 383 GNM Head coefficients to 52 channels with simultaneous webcam and iPhone recordings. |

The bundled and personal Mappers reduce small eyelid fluctuations and unintended eye closure while chewing. **Smoothing** defaults to 38. Setting it to 0 disables smoothing and the chewing correction.

1. Start webcam tracking and connect to iFacialMocap in **Compare iPhone**. GNM Tracker retries interrupted connections. If UDP 49983 is busy, check the app listed in the dialog.
2. For training, enable **Include training data**. Look at the center dot for the first three seconds of each take. Horizontal gaze compensation applies only to comparison and training.
3. After each take, review the time offset and pooled correlation across 49 channels. Select **Save CSV + training data** before returning to live view. Start with three 30–60 second recordings.
4. Stop tracking, open **Mapper → Personal mapper**, add the recordings and press **Train and save**. [Training and validation](docs/direct-mapper.md)

## Measurements

**Video test on 0.51** — Three clips fed into the camera pipeline with Edge and the bundled Mapper yielded 725 tracked frames per setting. The local VMC receiver measured 60.04 Hz at 60 fps without interpolation and 60.03 Hz at 30 fps with interpolation. Actual webcam throughput depends on the camera and exposure.

<details>
<summary>Version 0.36 benchmarks and iPhone correlation</summary>

### Tracking speed, VRAM and latency

With **Light · Edge** on a GeForce RTX 4070, GNM Tracker processed **59.93 frames per second** without interpolation while playing a 1080p, 60 fps test video on a loop. Peak VRAM usage was **784.42 MB**.

| Input and output mode | Tracked fps | UDP packets/s | Peak VRAM | Median latency | 95th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 fps, no interpolation | 59.93 | 59.93 | 784.42 MB | 28.22 ms | 42.71 ms | 53.63 ms |
| 30 fps, interpolated to 60 fps | 30.02 | 60.00 | 784.42 MB | 50.11 ms | 54.17 ms | 56.11 ms |

- **60 fps input** — The tracker processed all 3,117 frames across two 26-second runs. Three gaps between packets exceeded 50 ms. The longest was 65.39 ms.
- **30 fps input** — In 26 seconds, the tracker processed 780 frames and sent 1,560 packets, including 780 interpolated samples.

The tests ran a trial custom Mapper, simulated iPhone input and training data capture together, with UI rendering off. Measurements exclude the first 1.5 seconds of each run. VRAM figures cover dedicated GPU memory used by the tracking process.

Latency runs from frame acquisition to UDP receipt on the same PC. For interpolated samples, timing starts at the input time each sample represents. Camera exposure, USB transfer, and processing or rendering in VBridger and VTube Studio are outside this measurement.

### Expression correlation with iPhone

We applied **the standard corrections in 0.36** to three saved CSV recordings of a webcam and iFacialMocap on an iPhone tracking the same performance. On the 0.27 recording, the pooled correlation across 49 expressions was **0.834**. The mean of the individual channel correlations was **0.738**.

| Version at capture | Aligned frame pairs | Pooled r across 49 channels | Mean per-channel r | Mean absolute error (0–100) |
| --- | ---: | ---: | ---: | ---: |
| 0.27 | 1,921 | 0.834 | 0.738 | 4.81 |
| 0.19 | 2,194 | 0.809 | 0.702 | 5.91 |
| 0.18 | 752 | 0.804 | 0.702 | 6.14 |

We kept each recording’s original time offset and excluded `jawForward`, `mouthFunnel` and `mouthShrugUpper` from the 52 channels. Pooled Pearson correlation combines all 49 values from every frame where both sources had complete data. The per-channel means for 0.19 and 0.18 cover 48 channels because the tongue-out signal was constant.

All three recordings feature one person and were used to tune the corrections. The CSVs lack the eyelid geometry used to detect eye widening. For 0.19 and 0.18, some values before correction also had to be approximated. These CSVs lack the 383 expression coefficients. The table covers only the standard corrections in 0.36.

</details>

## Local control and privacy

- Camera capture, sending and iPhone reception start off. **Hide video** hides the video while analysis continues. Use **Stop tracking** to stop capture. Outputs carry numeric expressions and pose. Use unencrypted UDP only on trusted networks.
- **API** enables an authenticated local API. It is off by default. Connect only trusted clients because MCP clients can start capture and sending. [API and MCP setup and all 11 operations](docs/control.md)
- `%LOCALAPPDATA%\GNMTracker` holds settings, logs and VTS credentials. Comparison CSVs and training files contain facial motion. For distribution, share the original setup EXE or ZIP with the matching `.sha256` file.

## License

Original code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [third-party terms](THIRD_PARTY.en.md). GNM Tracker is independent of Google and the supported avatar apps.
