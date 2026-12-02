<img src="docs/readme/banner.jpg" alt="Whale Mix, a desktop app for blue whale call detection under ocean noise" width="1012">

# Whale Mix

**Find the call under the noise.** Whale Mix is a desktop app, and an independent student project, for blue whale call detection under ocean noise. The packaged app runs the Whale-Mix detector. A separate Python mix can also read MBARI Blue A scores, take Laya's one-pass second opinion, and sort each row into `call`, `not-call`, or `review`.

It is not an official MBARI project or endorsement.

[Live site](https://whalemix.vercel.app) · [Source](https://github.com/acheronx0577/whale-mix) · [Desktop App](https://whalemix.vercel.app/desktop)

<img src="docs/readme/badge-live.svg" alt="Live: Whale Mix site"> <img src="docs/readme/badge-release.svg" alt="Release: v0.4.0"> <img src="docs/readme/badge-desktop.svg" alt="Desktop: C++20 / Qt 6"> <img src="docs/readme/badge-next.svg" alt="Site: Next.js 16">

## What's new

Whale Mix 0.4.0 is on GitHub, and the live site is at [whalemix.vercel.app](https://whalemix.vercel.app). The detector in the packaged app is Whale-Mix.

- **Site.** A Next.js 16 marketing site at [whalemix.vercel.app](https://whalemix.vercel.app), with an interactive Whale Mix window on Home, pages for [How it Works](https://whalemix.vercel.app/research), [About the Project](https://whalemix.vercel.app/firm), [Data & Credits](https://whalemix.vercel.app/partnerships), [Notes](https://whalemix.vercel.app/journal), [Privacy](https://whalemix.vercel.app/privacy), and [Get the Code](https://whalemix.vercel.app/contact), and a right-edge badge that links to this repository.
- **Desktop App page.** [`/desktop`](https://whalemix.vercel.app/desktop) lists the Whale Mix 0.4.0 packages. Those packages include the Whale-Mix weights. The page also links the weight file that is already on release `v1.0-whale-mix`.
- **C++ desktop app, v0.4.0.** Whale Mix is a C++20 / Qt 6 app. The desktop workflow builds a Windows installer, a portable zip, and a universal macOS disk image, and puts `whale-mix-engine` plus `models/whale-mix` next to the app. The builds are unsigned. Light v1 is not included.
- **Headless CLI.** `whale-mix-cli --scores path/to/candidate-scores.csv --out out/mix` writes the same export without a window.

## Whale-Mix detector

Whale-Mix is a ConvNeXt + BiGRU detector for blue whale A calls, distilled from MBARI soft scores. Twelve years of the deep Pacific and counting: MBARI adds a new day of audio every day. As of Nov 30, 2026 that's 3,817 days, about 91,600 hours, about 33 million 10-second windows, and growing. Whale-Mix learned from 17.09 million of them, drawn from 1,138 days across every year — about 36 million 10-second windows in all, including the noise-filtering data. And if you want to, Whale-Mix can be trained on up to 40 million 10-second windows as the archive grows. It is separate from the Blue A + Laya mix rule below. The desktop inference worker runs Whale-Mix, not Light v1. Weights stay out of Git. From the repo root, `python app/engine/scripts/fetch_whale_mix.py` checks `whalemix_fp32.onnx` against the `v1.0-whale-mix` release SHA-256 and writes `models/whale-mix/`. The app reads that directory, or `WHALEMIX_MODEL_BUNDLE`. See `docs/local-model-wiring.md`. Refresh the dated archive count from the public `s3://pacific-sound-2khz` bucket with `python app/training/whale_mix/count_pacific_sound.py`.

![Whale-Mix sealed-test summary](docs/readme/whalemix-summary.png)

Sealed test, exact reviewed-span key: 163 files, 527.6 h, 1,537 calls. Matched recall means the highest threshold whose recall is at least Light v1's 75.47%.

| Model | F1 | AP | False alarms / hour |
|---|---:|---:|---:|
| Light v1 (retired baseline) | 75.18% | 0.7831 | 0.745 |
| MBARI | 80.70% | 0.8389 | 0.341 |
| Whale-Mix | 80.54% | 0.8723 | 0.354 |

Whale-Mix is 18.27M parameters. Input is a 52×100 log spectrogram (10.156 s, hop 5 s), normalized `(x + 11) / 2.7`. Training used a +7.5 s label offset. The default threshold is 0.378 (precision 86.3%, recall 75.5%). Window ROC-AUC is 0.940. Average precision is within ±0.005 of the official sweep.

### Whale-Mix vs MBARI: speed & size

CPU, 4 threads, batch 1. End-to-end is the same 1-hour 400 Hz file.

| | Whale-Mix ONNX fp32 | MBARI ResNet50 (TensorFlow) |
|---|---:|---:|
| ms / window | 19.0 | 28.4 |
| Inference / audio hour | ~14 s | 19.1 s |
| End-to-end / audio hour | 21.5 s | 35.7 s |
| Peak RAM | 243 MB | 1.3 GB |
| Parameters | 18.27 M | 23.59 M |
| On disk | 70 MB ONNX | 276 MB SavedModel |

The SavedModel includes unused optimizer slots. The published tarball is 242 MB. PyTorch on CPU is 32 ms/window and 0.5 GB. The checkpoint is 219.5 MB.

GPU, RTX 5090. These are different workloads, not a head-to-head: Whale-Mix scored 527.6 h of sealed audio in 97 s (~19,600× real time). MBARI scored 504 h of 2 kHz MARS, end to end, in 571 s (~3,180×).

A round-1 fine-tune on human labels did not help (F1 80.14). Per-recorder thresholds on held-out recorders span 0.17–0.35, so check the threshold on a few labelled hours of a new recorder before locking it.

Training, the exact key, the ONNX export, and those two studies live under `app/training`.

## Method

The question the project is recording toward is: does the call score change when the 63 Hz level is higher? That level is MBARI's stand-in for low-frequency noise. A whale-call harmonic or the recorder can raise it, so a high number does not by itself prove a ship was present.

Blue A reads a 25-second picture from an original 2 kHz recording and returns two scores. `bat` is the call score. `baf` is the not-a-call score. The bigger score is Blue A's label for that picture. Ties go to `not-call`.

Laya is a second opinion. It reads the written row and answers in one pass, with a choice and the probability it gave that choice. After the rows are sorted, Laya can also read the counts once; that reading is written under the counts in `report.md`. The mix keeps both answers (`whale_mix/mix.py` and `app/core/src/rules.cpp`):

- When they agree, the row keeps that label (`agree`).
- When Laya's choice probability is under 0.6, or Laya is missing, Blue A's label stays (`blue-a`).
- When they disagree and Laya is confident, the row goes to `review` (`disagree`). Both scores stay on the row.

The export then writes three piles — `call`, `not-call`, and `review` — each with a manifest, plus `decisions.csv`, `decisions.json`, and `report.md`.

Recordings come from the Pacific Sound archive. The picture step and the starting weights are MBARI's Blue A model. The one-pass check is Laya. Audio, pictures, score tables, Blue A weights, and Laya weights stay outside this repository.

## Data flow

```mermaid
flowchart LR
  A[Pacific Sound 2 kHz] --> B[Blue A 25 s pictures]
  B --> C[bat / baf scores]
  C --> D[Laya one-pass check]
  C --> E[Mix rule]
  D --> E
  E --> F[call]
  E --> G[not-call]
  E --> H[review]
  F --> I[Export]
  G --> I
  H --> I
  I --> J[decisions.csv, json, report.md]
```

<p align="center">
  <img src="docs/readme/pipeline.svg" alt="Data flow: Pacific Sound recordings to Blue A scores, an optional Laya check, the mix rule, call / not-call / review piles, and the export" width="980">
</p>

*Pacific Sound recordings go to Blue A as 25-second pictures. Blue A writes `bat` and `baf`. Laya, when a choice is present, is a one-pass check on each written row. The mix rule fills the piles. A row without Laya columns keeps Blue A's label.*

## Figures

**Figure 1.** Home. The faceted whale hero, and the line the project is built around.

<p align="center">
  <img src="docs/readme/home.jpg" alt="Figure 1. Whale Mix home page, Find the call under the noise" width="1012">
</p>

**Figure 2.** The interactive Whale-Mix demo on Home. It scores a compact sample of local WAV files and lets you inspect a window. This is the site demo, not a results chart.

<p align="center">
  <img src="docs/readme/demo.jpg" alt="Figure 2. Interactive Whale-Mix demo on the home page, scoring sample WAV files" width="1012">
</p>

**Figure 3.** Desktop App at [`/desktop`](https://whalemix.vercel.app/desktop). This is the live 0.4.0 page. The packages include the Whale-Mix weights. Builds are unsigned.

<p align="center">
  <img src="docs/readme/desktop.jpg" alt="Figure 3. Desktop App downloads for Whale Mix" width="1012">
</p>

**Figure 4.** How it Works at [`/research`](https://whalemix.vercel.app/research). Whale-Mix was trained on 1,138 files and 17.09 million windows from 2015–2026. Sealed-test recall is 75.5%, at about 260× real time.

<p align="center">
  <img src="docs/readme/method.jpg" alt="Figure 4. How it Works: Whale-Mix training size, sealed-test recall, and real-time factor" width="1012">
</p>

**Figure 5.** Home on a phone.

<p align="center">
  <img src="docs/readme/phone-home.jpg" alt="Figure 5. Whale Mix home page on a phone" width="390">
</p>

## Downloads

Whale Mix 0.4.0 is the current Whale-Mix desktop build. It was published on [v0.4.0](https://github.com/acheronx0577/whale-mix/releases/tag/v0.4.0) on 28 November 2026 (America/Los_Angeles). The desktop workflow writes `whale-mix-engine` and `models/whale-mix` into the Windows zip, the Windows installer, and the macOS app before it packs them. The builds are unsigned.

The weight file is also published on its own: [whalemix_fp32.onnx](https://github.com/acheronx0577/whale-mix/releases/download/v1.0-whale-mix/whalemix_fp32.onnx) (73,183,775 bytes, SHA-256 `5898d6671e29a3d50c2e03c9664371a26e6f1e702ff77e440ba569becea1277b`) on [v1.0-whale-mix](https://github.com/acheronx0577/whale-mix/releases/tag/v1.0-whale-mix). Checksums are in [SHA256SUMS.txt](https://github.com/acheronx0577/whale-mix/releases/download/v1.0-whale-mix/SHA256SUMS.txt).

The previous [v0.3.0](https://github.com/acheronx0577/whale-mix/releases/tag/v0.3.0) desktop packages are the Light-era build. They do not contain Whale-Mix. Do not use them as the current app.

| Package | File | Link |
|---|---|---|
| Windows installer | `WhaleMix-0.4.0-windows-x64-setup.exe` | [Download](https://github.com/acheronx0577/whale-mix/releases/download/v0.4.0/WhaleMix-0.4.0-windows-x64-setup.exe) |
| Windows portable zip | `WhaleMix-0.4.0-windows-x64.zip` | [Download](https://github.com/acheronx0577/whale-mix/releases/download/v0.4.0/WhaleMix-0.4.0-windows-x64.zip). Contains `whale-mix-engine.exe` and `models/whale-mix/model.onnx` |
| macOS disk image | `WhaleMix-0.4.0-macos.dmg` | [Download](https://github.com/acheronx0577/whale-mix/releases/download/v0.4.0/WhaleMix-0.4.0-macos.dmg). The app bundle contains the engine and `models/whale-mix` |
| Whale-Mix weights | [whalemix_fp32.onnx](https://github.com/acheronx0577/whale-mix/releases/download/v1.0-whale-mix/whalemix_fp32.onnx) | Already on [`v1.0-whale-mix`](https://github.com/acheronx0577/whale-mix/releases/tag/v1.0-whale-mix) |

The live download page is [`/desktop`](https://whalemix.vercel.app/desktop).

## Results

Recorded 2026-10-13. Six five-minute clips from the 2025-11-01 Pacific Sound file, Samples A through F. Blue A scored 69 pictures on the original files. One picture scored higher for `bat`: Sample A, 92.4–98.6 seconds, `bat` 0.507 and `baf` 0.493. The other 68 scored higher for `baf`. None reached 0.7.

| Sample | Pictures | Bigger `bat` | Highest `bat` |
| --- | --- | --- | --- |
| A | 7 | 1 | 0.507 |
| B | 9 | 0 | 0.030 |
| C | 6 | 0 | 0.073 |
| D | 20 | 0 | 0.044 |
| E | 22 | 0 | 0.034 |
| F | 5 | 0 | 0.041 |

Calibrated 63 Hz medians for the first four clips, dB re 1 μPa²/Hz: A 70.622, C 71.485, B 76.229, D 77.448. The call score stays near 0.03 in both the quieter pair and the noisier pair.

The original files are too quiet for a human ear. Louder copies are for listening only. Ear labels written earlier are the weak part of the record, so this set does not support a miss rate, a false-alarm rate, or a noise comparison. The six clips are too few to answer the question.

A one-row run of `whale_mix` on the Sample A picture above returned Laya choice `call` at probability 0.743. The mix label was `call`, reason `agree`.

MBARI's published blueA validation F1 is 0.9454 for candidate pictures. That number is MBARI's, measured on their validation set. It is not a result from this project.

## Stack

| Layer | Technology |
|---|---|
| Desktop app | C++20, Qt 6 (6.8.3 in CI; CMake requires 6.5+), CMake 3.25; optimized zero-allocation table scroll, D3D GPU texture blitting, O(1) font cache |
| Headless CLI | `whale-mix-cli`, same mix and export rules as the window |
| Python pipeline | `python -m whale_mix` (stdlib for the mix; the `laya` package for the check; OpenCV, NumPy, and TensorFlow for `score --image`) |
| Site | Next.js 16.4.6 (Turbopack), React 19.2.8, GSAP 3.15.1, Lenis 1.3.8, three.js 0.186.1, @unlocalhosted/dither-icons 0.2.6 |
| Web Quality & SEO | Dynamic `sitemap.xml`, `robots.txt`, and Schema.org JSON-LD structured data on the live site |
| Favicon Suite | Google Search-compliant 48×48 PNG, multi-resolution 16/32/48 ICO, 180×180 Apple Touch Icon, 192/512 PWA icons |
| Fonts | Google Sans Flex and Google Sans Code (OFL 1.1) |
| Packaging | Inno Setup (Windows), universal macOS .dmg (arm64 and x86_64) |
| Quality | `unittest` for the Python mix, CTest / GoogleTest / Qt Test for the desktop app, GitHub Actions `desktop` workflow |

## Quick start

```sh
git clone https://github.com/acheronx0577/whale-mix.git
cd whale-mix
```

To run the packaged app, download a Whale Mix 0.4.0 build from the table above, or from the [desktop page](https://whalemix.vercel.app/desktop). The weights file on `v1.0-whale-mix` is already published.

The Python mix, from the repo root, scores, sorts, and exports in one command. Blue A weights and Laya weights stay outside this repository, so `sort` and `run` need a local Laya checkpoint.

```sh
python -m whale_mix run --scores path/to/candidate-scores.csv --out out/mix
```

The marketing site is at [whalemix.vercel.app](https://whalemix.vercel.app). Its source is not in this repository.

<details>
<summary>CLI usage, tests, data, and environment</summary>

Each Python step also runs alone:

```sh
python -m whale_mix score --scores path/to/candidate-scores.csv --out out/sound.csv
python -m whale_mix sort --table out/sound.csv --out out/sorted.csv
python -m whale_mix export --table out/sorted.csv --out out/mix
python -m whale_mix analyze --table out/mix/decisions.csv --out out/mix
```

`score --image picture.jpg` scores one spectrogram with the local Blue A weights. The export writes the technical files first: `decisions.csv`, `decisions.json`, and `call`, `not-call`, and `review` folders. `report.md` is written after those files. An optional `--noise` CSV with `sample_id` and `noise_db` attaches a 63 Hz level to each sample in that report.

Headless desktop export:

```sh
whale-mix-cli --scores path/to/candidate-scores.csv --out out/mix [--noise path/to/noise.csv]
```

Input CSV columns. Required: `timestamp` (or `start_time` / `time`), `bat`, `baf`. Optional: `sample_id`, `laya_choice`, `laya_probability` (or `laya_prob`), `image_file`, `duration_s`.

Build the desktop app from source (Windows example). Visual Studio 2022 with the Desktop development with C++ workload, and Qt 6.8.3 with `qtimageformats`:

```powershell
cmake --preset windows-msvc
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release
```

The Windows binary lands at `build/windows-msvc/app/Release/whale-mix.exe`. On macOS, `cmake --preset macos`, then `cmake --build --preset macos-release`. The deployment target is macOS 12.0.

Python mix tests, from the repo root:

```sh
python -m unittest tests.test_mix
```

Environment variables used by the Python CLI, all optional overrides for local model paths: `WHALE_LAYA`, `WHALE_BLUE_A_MODEL`, `WHALE_BLUE_A_PYTHON`. None of those weights are in this repository. `score --image` needs a Python that has TensorFlow, OpenCV, and NumPy.

Keyboard shortcuts in the desktop app: `Ctrl/Cmd O` opens a score CSV, `Ctrl/Cmd E` exports, `Ctrl/Cmd F` focuses search, `J` / `K` move the row, `C` / `N` / `R` override the selected row to call, not-call, or review, `Ctrl/Cmd Z` undoes the last override.

</details>

## Credits

An independent student project. Not an official MBARI project or endorsement.

- The [Pacific Sound archive](https://www.mbari.org/project/open-acoustic-data/) provides daily 2 kHz recordings. The [AWS Open Data registry](https://registry.opendata.aws/pacific-sound/) lists the recordings and `s3://pacific-sound-models` under **CC BY 4.0**. Attribute Monterey Bay Aquarium Research Institute, link the registry and the [model page](https://docs.mbari.org/pacific-sound/models/), and note changes. The full text is in [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0).
- The picture step and the starting weights are MBARI's [Blue A](https://docs.mbari.org/pacific-sound/notebooks/bluewhales/classify/blueA/PacificSoundClassifyBlueA/) model.
- The interactive website template, motion layout, and canvas dither shader concept are adapted from [Codegrid](https://www.youtube.com/@codegrid).
- Laya's English checkpoint is Apache-2.0: [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya). This repository does not include those weights.
- Qt 6 is used under LGPLv3 (dynamic linking). Google Sans Flex and Google Sans Code are under the SIL Open Font License 1.1.
- Original code in this repository is under the MIT license in [LICENSE](LICENSE). That license does not replace the CC BY 4.0 terms for MBARI material or the Apache-2.0 terms for Laya.
- MBARI's [shipping-noise notebook](https://docs.mbari.org/pacific-sound/notebooks/shippingnoise/PacificSoundShippingNoiseAnalysis/) is GPL-3.0. This repository does not include that notebook.

Sources: [Pacific Sound quickstart](https://docs.mbari.org/pacific-sound/quickstart/), [data registry](https://registry.opendata.aws/pacific-sound/), [Blue A model page](https://docs.mbari.org/pacific-sound/models/), [Laya checkpoint](https://huggingface.co/convaiinnovations/laya).

Inquiries go through [Get the Code](https://whalemix.vercel.app/contact) or the GitHub repository.
