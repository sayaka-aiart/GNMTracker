# GNM Tracker

[日本語](README.md) · [User guide (Japanese)](使い方.txt) · [Search parameters](parameters.html) · [CSV](parameters.csv) · [Build from source](docs/setup.md)

> **GNM Tracker is in beta and under active development.** Features and controls may change in future updates.

## Download for Windows (0.53.0 Beta)

**[⬇ Installer (recommended)](https://github.com/sayaka-aiart/GNMTracker/releases/download/v0.53.0/GNMTracker-0.53.0-Setup-x64.exe)** · **[⬇ ZIP archive](https://github.com/sayaka-aiart/GNMTracker/releases/download/v0.53.0/GNMTracker-0.53.0-Windows-x64.zip)**

Requires Windows 11 x64 and an NVIDIA GPU. An internet connection is required for initial setup. [Release notes and SHA-256 checksums](https://github.com/sayaka-aiart/GNMTracker/releases/tag/v0.53.0)

---

GNM Tracker follows one face in a webcam feed or video and sends expressions, gaze and head rotation to VTube Studio and VRM apps. It runs Google GNM on your PC to estimate 729 facial landmarks and 3D shape. An ordinary webcam is enough.

## Using Hybrid in 0.53.0 Beta

The installer and ZIP use the same **Hybrid** tracker. Your NVIDIA GPU detects 729 facial landmarks. The CPU estimates 383 expression coefficients, head pose, gaze and cheek movement. Setup prepares everything needed for tracking, with no model selection or extra model downloads.

A new profile uses the **bundled mapper** with MediaPipe-trained corrections and lip contact detection. With your webcam running, face forward, gently close your lips, click **Neutral** and hold still for about 1.2 seconds. Register once for Hybrid even after an upgrade. This enables lip contact correction. [Mapper settings and data layout (Japanese)](docs/direct-mapper.md)

Choose the initial language during setup. Use **English** or **日本語** at the top right to switch at any time.

![GNM Tracker 0.53.0 tracking facial landmarks with Hybrid. Expression and gaze meters are on the right and output controls are below.](docs/tracking.png)

*Demo 1 by Google LLC (GNM Team) runs at 10 fps. Video is hidden and external output is off.*

## Install on Windows

Use Windows 11 x64, an NVIDIA GPU with compute capability 7.5 or higher and a driver that supports CUDA 13. The test machine used a GeForce RTX 4070.

Download one of the following files from **Releases → v0.53.0 → Assets** on GitHub. The installer is recommended for first-time users. `Source code (zip)` contains the source files for developers.

| Package | How to install |
| --- | --- |
| `GNMTracker-0.53.0-Setup-x64.exe` | Choose **English**, review the GPU check and terms, then install in a dedicated folder. Launch from the Start menu. |
| `GNMTracker-0.53.0-Windows-x64.zip` | Extract everything into a new writable folder. Open `GNMTracker.exe`, choose **English**, read the notices under **View terms** and click **Start setup**. |

The binaries are unsigned. In the download folder, run the PowerShell command for your file. Compare the hash with the first 64 characters in the matching `.sha256` file.

```powershell
Get-FileHash -Algorithm SHA256 .\GNMTracker-0.53.0-Setup-x64.exe
Get-FileHash -Algorithm SHA256 .\GNMTracker-0.53.0-Windows-x64.zip
```

Both editions download the required models and libraries, verify SHA-256 hashes and build a landmark engine for your GPU. If Visual C++ x64 is missing, setup downloads it from Microsoft and requests administrator approval. Allow several minutes or more for conversion and preferably 20 GB of free space on the system drive.

Compatible versions reuse `%LOCALAPPDATA%\GNMTracker\shared`. Uninstalling leaves the shared files and user settings in place. [Downloads, terms and resuming setup](RUNTIME.en.md)

## Try a demo first

If the app opens in Japanese, click **English** at the top right of the main window.

1. Choose **Video input → Demo 1**, then press **Start tracking**. Watch the eye and mouth meters on the right.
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
| Default | Register a neutral pose to use corrections for eyes, brows, cheeks and mouth. |
| Bundled mapper | Selected on first launch. Choose **Apply bundled mapper** for 39 channels trained on seven recordings of one person. The other 13, including gaze, use standard tracking. The recordings are excluded. |
| Personal mapper | Train a mapping from 383 GNM Head coefficients to 52 channels with simultaneous webcam and iPhone recordings. |

The bundled and personal Mappers reduce small eyelid fluctuations and unintended eye closure while chewing. **Smoothing** defaults to 38. Setting it to 0 disables smoothing and the chewing correction.

1. Start webcam tracking and connect to iFacialMocap in **Compare iPhone**. GNM Tracker retries interrupted connections. If UDP 49983 is busy, check the app listed in the dialog.
2. For training, enable **Include training data**. Look at the center dot for the first three seconds of each take. Horizontal gaze compensation applies only to comparison and training.
3. After each take, review the time offset and pooled correlation across 49 channels. Select **Save CSV + training data** before returning to live view. Start with three 30–60 second recordings.
4. Stop tracking, open **Mapper → Personal mapper**, add the recordings and press **Train and save**. [Training and validation](docs/direct-mapper.md)

Each row of `mapper_training.npz` pairs 729 webcam landmarks, 383 expression coefficients, head rotation and position, and both eyes' rotations with the time-aligned iPhone expressions, head pose and gaze. No audio or video is recorded. Hover over the save message for counts of complete iPhone head and eye measurements. The personal Mapper also accepts older files. [Array layout and missing values (Japanese)](docs/direct-mapper.md#保存する数値)

## Hybrid measurements

### Tracking speed and GPU memory

We tested the 0.53.0 tracking pipeline on Windows 11 with a Ryzen 9 9900X and a GeForce RTX 4070. The 1280×720 test video played synthetic GNM demos 2, 3 and 1 in order, each looped back and forth for 12 seconds at 60 fps. We registered a neutral pose with the bundled mapper and corrections enabled. Each run covers 30 seconds after a three-second warm-up. UI rendering, external output and interpolation were off.

| Tracking limit | Runs | Tracked frames | Tracking rate | Median latency | 95th percentile latency | Peak dedicated GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 fps | 3 | 5,399 / 5,400 | 59.97–60.00 fps | 7.65–8.37 ms | 9.60–10.37 ms | 223 MiB |
| 30 fps | 1 | 900 / 900 | 30.00 fps | 18.57 ms | 25.38 ms | 223 MiB |
| 20 fps | 1 | 600 / 600 | 20.01 fps | 17.09 ms | 25.73 ms | 223 MiB |

Latency runs from the input frame timestamp to the tracking result, including time waiting for frame selection. The ranges at 60 fps cover the three runs. Windows dedicated GPU memory counters were sampled for the tracking process about every 250 ms. These figures exclude camera exposure, avatar rendering, streaming software and setup.

### Lip contact

We manually labeled every tenth frame from four 24 fps clips of 241 frames each. Of the 100 samples, three were ambiguous and excluded. After neutral calibration, we treated a VTube Studio direct `MouthOpen` value of 0.022 or less as closed. This agreed with **80 of 81 closed frames and all 16 open frames**.

These clips were also used to tune the corrections. The threshold was chosen for the test avatar. Results may differ with other faces and rigs.

### Cheek calibration

We simulated cheek movement by displacing cheek regions in the first frame of each synthetic demo. Calibration succeeded on the three near-neutral faces. Hybrid identified the correct side in all six one-sided trials on those faces. **Calibration failed on the smiling first frame of Demo 1.** When using a camera, register a relaxed face with your lips closed, then puff both cheeks without smiling. This test used image deformation and does not measure accuracy on real cheek puffs.

## Local control and privacy

- Camera capture, sending and iPhone reception start off. **Hide video** hides the video while analysis continues. Use **Stop tracking** to stop capture. Outputs carry numeric expressions and pose. Use unencrypted UDP only on trusted networks.
- **API** enables an authenticated local API. It is off by default. Connect only trusted clients because MCP clients can start capture and sending. [API and MCP setup and all 11 operations](docs/control.md)
- `%LOCALAPPDATA%\GNMTracker` holds settings, logs and VTS credentials. Comparison CSVs and training files contain facial motion. For distribution, share the original setup EXE or ZIP with the matching `.sha256` file.

## License

Original code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [third-party terms](THIRD_PARTY.en.md). GNM Tracker is independent of Google and the supported avatar apps.
