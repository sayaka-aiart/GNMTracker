# GNM Tracker

[日本語](README.md) · [User guide (Japanese)](使い方.txt) · [Search parameters](parameters.html) · [CSV](parameters.csv) · [Build from source](docs/setup.md)

> **GNM Tracker is in beta and under active development.** Features and controls may change in future updates.

## Download for Windows (0.55.0 Beta)

**[⬇ Installer (recommended)](https://github.com/sayaka-aiart/GNMTracker/releases/download/v0.55.0/GNMTracker-0.55.0-Setup-x64.exe)** · **[⬇ ZIP archive](https://github.com/sayaka-aiart/GNMTracker/releases/download/v0.55.0/GNMTracker-0.55.0-Windows-x64.zip)**

Requires Windows 11 x64 and a DirectX 12 GPU. Only installing a missing or outdated Visual C++ x64 runtime requires internet access. [Release notes and SHA-256 checksums](https://github.com/sayaka-aiart/GNMTracker/releases/tag/v0.55.0)

---

GNM Tracker follows one face in a webcam feed or video and sends expressions, gaze and head rotation to VTube Studio and VRM apps. It runs Google GNM on your PC to estimate 729 facial landmarks and 3D shape. An ordinary webcam is enough.

## Using Hybrid in 0.55.0 Beta

In VTube Studio Direct and VMC, open **Mapping** under **Output** to customize names, ranges, inversion and enabled channels for each model. The default preset preserves the original output.

Both Windows packages use **Hybrid**. DirectML FP16 detects 729 facial landmarks on the GPU. The CPU estimates 383 expression coefficients, head pose, gaze and cheek motion. Setup requires no model selection or GPU engine build.

A new profile uses the **bundled mapper** with MediaPipe-trained corrections and lip contact detection. With your webcam running, face forward, gently close your lips, click **Neutral** and hold still for about 1.2 seconds. Register once for Hybrid even after an upgrade. This enables lip contact correction. [Mapper settings and data layout (Japanese)](docs/direct-mapper.md)

Choose the initial language during setup. Use **English** or **日本語** at the top right to switch at any time.

![GNM Tracker 0.54.1 tracking facial landmarks with Hybrid. Expression and gaze meters are on the right and output controls are below.](docs/tracking.png)

*Demo 1 by Google LLC (GNM Team) runs at 10 fps. Video is hidden and external output is off.*

## Install on Windows

Use Windows 11 x64 with a DirectX 12 GPU. Allow 2 GB of free space. We tested a GeForce RTX 4070 and an integrated AMD Radeon. Compatibility and performance on discrete AMD and Intel GPUs remain unverified.

Download one of the following files from **Releases → v0.55.0 → Assets** on GitHub. The installer is recommended for first-time users. `Source code (zip)` contains the source files for developers.

| Package | How to install |
| --- | --- |
| `GNMTracker-0.55.0-Setup-x64.exe` | Choose **English**, review the DirectX check and terms, then install in a dedicated folder. Launch from the Start menu. |
| `GNMTracker-0.55.0-Windows-x64.zip` | Extract everything into a new writable folder. Open `GNMTracker.exe`, choose **English**, read the notices under **View terms** and click **Agree and start**. |

The binaries are unsigned. In the download folder, run the PowerShell command for your file. Compare the hash with the first 64 characters in the matching `.sha256` file.

```powershell
Get-FileHash -Algorithm SHA256 .\GNMTracker-0.55.0-Setup-x64.exe
Get-FileHash -Algorithm SHA256 .\GNMTracker-0.55.0-Windows-x64.zip
```

Setup verifies the bundled runtime and models against SHA-256 hashes and checks tracking with a synthetic demo. Only a missing or outdated Visual C++ x64 runtime (minimum 14.52.37025) requires a download of about 19 MB from Microsoft. Administrator approval may be required.

**[Upgrading from 0.54.3 or 0.54.4](docs/releases/v0.55.0.md#english)** keeps the same shared runtime, models and mapper selection. For ZIP updates, extract to a new folder. [Storage and licenses](RUNTIME.en.md)

The only mapper in this release is the Hybrid inference model. Personal mappers, iPhone comparison recordings and training datasets are excluded. The four original public synthetic demos from Google GNM remain included. Corresponding third-party source is provided separately in `GNMTracker-0.55.0-ThirdParty-Sources.zip`.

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

Hybrid checks jaw movement and tongue position to reduce false tongue extension when you open your mouth wide or a microphone or drink covers your lips. The meters and all output routes share this check, including the four tongue directions in VPOYO. iPhone comparisons keep the values from before this check for analysis.

In Hybrid, enable **Expression settings → Refine eyes, brows, cheeks and mouth** to track sideways movement of a raised tongue in both VPOYO presets and in VTube Studio direct mode. For direct mode, enable **OpenXR extras** and map `GNMXRTongueLeft` and `GNMXRTongueRight` on the model. The sender uses the usual left and right inputs when the tip is hidden or the tongue is lowered. Extension and height stay unchanged.

### Match an existing model’s inputs

Stop sending, select **VTube Studio · Direct** or **VMC · VRM apps** under **Output**, then open **Mapping**. The default preset preserves the original names and values.

1. Expand a group such as Brows, Eyes, Mouth or Tongue. You can also search by motion, original name or output name.
2. In direct mode, choose **Read from VTS** to pick a registered input. For example, enable OpenXR extras and map `GNMXRTongueLeft` to an existing `TongueLeft` input. New inputs are created when output starts. Assign them to the model in VTS. For VMC, enter an expression name recognized by the receiver.
3. You can disable individual channels, set their output range or invert the values. If two channels use the same output name, disable one or rename it.
4. Enter a model or preset name and click **Apply**. Switch presets manually when changing models. VMC keeps separate presets for each IP, port and expression format. Use **Import** and **Export** to share JSON presets or **Restore default** to return to the original mapping.

VBridger, combined mode and iFacialMocap keep their existing wire formats.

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

**Shared gaze + 4 OpenXR tongue directions** reverses only the horizontal tongue signals after applying your mirror setting. Keep the assignments in the table above. If you previously swapped the two tongue directions by hand, restore the assignments shown above.

**Other VRM apps** can use Perfect Sync, ARKit or standard VRM names. The head sends rotation with position set to zero. If the neck shrinks, disable bone position updates on the receiver. [VMC and legacy mappings](使い方.txt)

## Tune expressions and compare with iPhone

In Hybrid, enable **Expression settings → Refine eyes, brows, cheeks and mouth** to improve tongue lift and cheek movement.

- The existing tongue extension correction uses the tip, lips and brightness inside the mouth for up to 230 ms. A bundled CPU model (about 40 KB) looks at the mouth area to recover small curls and sweeps along the lip. Clear lifts reduce conflicting downward motion. When the tongue remains visible along the upper lip, Hybrid also uses extension detected in the past 460 ms to support `GNMXRTongueUp`. Losing the face clears this history.
- For cheeks, calibrate **Neutral** with your lips gently closed and map `MTCheekPuffLeft` and `MTCheekPuffRight` in VTube Studio. Hybrid checks the outline and cheek movement as pressure shifts from side to side. It combines changes in mouth width, lip corners and facial outline to avoid inflating both cheeks when you frown or release a puff. A separate **Cheeks** calibration takes priority.

Under **Expression settings**, the 52 ARKit-compatible channels can be extended with 22 distinct channels from 68 OpenXR measurements and up to 65 of the 83 GNM-specific channels. Extra output is off by default. VTS supports up to 100 custom inputs in direct mode and 97 in combined mode. [Ranges and output destinations](parameters.html)

Choose an expression mapping method under **Mapper**.

| Method | How it works |
| --- | --- |
| Default | Register a neutral pose to use corrections for eyes, brows, cheeks and mouth. |
| Bundled mapper | Selected on first launch. Choose **Apply bundled mapper** for 39 channels trained on one person's iPhone recordings and clips of other faces. Standard tracking supplies the other 13, including gaze. With Hybrid correction enabled, two models jointly refine seven values across both groups, covering cheek puff, left and right smiles and frowns, and sideways mouth movement. When you keep your cheeks puffed with your lips closed, the mapper uses mouth shape and cheek movement to keep the response steady. The recordings are excluded. |
| Personal mapper | Train a mapping from 383 GNM Head coefficients to 52 channels with simultaneous webcam and iPhone recordings. Cheek puff, mouth corners and sideways mouth movement use the same correction as the bundled mapper. You can turn it off. |

The bundled and personal Mappers reduce small eyelid fluctuations and unintended eye closure while chewing. **Smoothing** defaults to 38. Setting it to 0 disables smoothing and the chewing correction.

1. Start webcam tracking and connect to iFacialMocap in **Compare iPhone**. GNM Tracker retries interrupted connections. If UDP 49983 is busy, check the app listed in the dialog.
2. For training, enable **Include training data**. Look at the center dot for the first three seconds of each take. Horizontal gaze compensation applies only to comparison and training.
3. After each take, review the time offset and pooled correlation across 49 channels. Select **Save CSV + training data** before returning to live view. Start with three 30–60 second recordings.
4. Stop tracking, open **Mapper → Personal mapper**, add the recordings and press **Train and save**. [Training and validation](docs/direct-mapper.md)

Each row of `mapper_training.npz` pairs 729 webcam landmarks, 383 expression coefficients, head rotation and position, and both eyes' rotations with the time-aligned iPhone expressions, head pose and gaze. No audio or video is recorded. Hover over the save message for counts of complete iPhone head and eye measurements. The personal Mapper also accepts older files. [Array layout and missing values (Japanese)](docs/direct-mapper.md#保存する数値)

## Hybrid measurements

### Tracking rate and latency

In the previous Hybrid benchmark on Windows 11 with a Ryzen 9 9900X, GeForce RTX 4070 and integrated AMD Radeon, we replayed the same 720p 60 fps video. GNM synthetic demos 2, 3 and 1 each looped back and forth for 12 seconds. We registered a neutral pose with the bundled Mapper and ran each configuration once for 30 seconds after a three-second warm-up. Interpolation, external output and preview rendering were off.

| GPU selection | Tracked frames | Actual rate | Median latency | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Automatic, high performance preferred | 1,800 / 1,800 | 60.00 fps | 10.11 ms | 14.20 ms |
| Integrated Radeon selected explicitly | 399 / 1,800 | 13.29 fps | 83.87 ms | 91.64 ms |

Latency covers frame acquisition through the tracking result. Camera exposure and avatar rendering are excluded. Even after setup succeeds, performance depends on your GPU and other apps. A warning appears below the preview if tracking stays below 75% of the lower of the actual input rate and the tracking cap for three seconds.

### Expression correction checks

We compared DirectML with the earlier TensorRT Hybrid tracker on seven held-out clips at 24 fps. Across 1,478 frames tracked by both, the mean distance over 729 landmarks was 0.48 px and the mean absolute difference over 52 expression channels was 0.26 points on a 100-point scale. Both missed the same 209 frames.

With the tongue, pucker and blink-related gaze corrections enabled or disabled on both backends, the same five frames exceeded a 10-point difference, all in horizontal gaze. The clips lacked strong tongue extensions. These figures measure agreement between backends. Accuracy against actual facial movements remains unverified.

## Local control and privacy

- Camera capture, sending and iPhone reception start off. **Hide video** hides the video while analysis continues. Use **Stop tracking** to stop capture. Outputs carry numeric expressions and pose. Use unencrypted UDP only on trusted networks.
- **API** enables an authenticated local API. It is off by default. Connect only trusted clients because MCP clients can start capture and sending. [API and MCP setup and all 11 operations](docs/control.md)
- `%LOCALAPPDATA%\GNMTracker` holds settings, logs and VTS credentials. Comparison CSVs and training files contain facial motion. For distribution, share the original setup EXE or ZIP with the matching `.sha256` file.

## License

Original code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [third-party terms](THIRD_PARTY.en.md). GNM Tracker is independent of Google and the supported avatar apps.
