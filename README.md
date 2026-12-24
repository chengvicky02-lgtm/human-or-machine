![Human or Machine? AI Music Detection Lab, with a vinyl record on a lavender sleeve](docs/assets/hero.png)

# Human or Machine?

**Can a music detector still recognize generated tracks when the encoder, generator or clip length changes?** This interactive lab compares four detectors and follows their mistakes back to individual recordings.

![Python 3.12–3.13, PyTorch 2.8, Transformers 4.57, Gradio 5.50 and uv](docs/assets/stack.svg)

[Run locally](#quick-start) · [Explore the lab](#web-application) · [Compare models](#experimental-results) · [Reproduce the experiments](docs/reproduction.md)

## Key findings

- **The recording source gives away the label.** Metadata alone reached 1.000 ROC-AUC. All 1,500 generated tracks in the Expanded sample arrived at 16 kHz. Every human recording arrived at a higher rate.
- **Common encoding changed the ranking.** On the same 207 Pilot test tracks, the CNN fell from 1.000 to 0.595 ROC-AUC when only test audio was standardized. Retraining on standardized audio recovered part of the loss, reaching 0.875.
- **Frozen AST led the matched comparison.** It reached 0.963 ROC-AUC and 0.894 F1. It flagged 7 of 104 human recordings, compared with 43 for the retrained CNN.
- **A useful ranking can fail at the decision threshold.** The Expanded Frozen AST detected 27 of 120 Udio tracks after training on Suno. In the reverse direction it detected 116 of 120 Suno tracks.

## Web application

![The Gradio workspace comparing two held-out examples under matched training, with Frozen AST selected](docs/assets/comparison.png)

Upload an MP3, WAV or FLAC file to audition it and compare all four models. Switch between **Original Training** and **Matched Audio Training** to see how preprocessing and the validation threshold change together. The default is matched Frozen AST with logistic regression.

The waveform, log-Mel spectrogram and segment scores share a time axis. The Pilot detector uses one central window for the track decision. Markers distinguish that window from additional scores along the timeline.

<details>
<summary>Audio analysis, Research, full desktop and mobile views</summary>

![Waveform, log-Mel spectrogram and time-aligned segment scores for the Udio example](docs/assets/audio-analysis.png)

![Research dashboard showing the four training and test combinations](docs/assets/research-four-way.jpg)

[Human recording · desktop](docs/assets/detector-desktop.jpg) · [Generated recording · desktop](docs/assets/matched-detection-result.jpg) · [Mobile view](docs/assets/detector-mobile.jpg)

</details>

The screenshots show a local installation with authorized Pilot audio. A fresh checkout shows the saved example scores. Listening to those examples requires the corresponding [local recordings](docs/reproduction.md#pilot). You can analyze your own audio without downloading a dataset.

## Experimental results

### What happens when the encoding changes?

Each cell reports **ROC-AUC / AI-class F1** on the same 207 held-out Pilot tracks. The arrow goes from training to test conditions. Each model keeps the threshold chosen on its own training condition's validation split for both tests.

| Model | Original → Original | Original → Matched | Matched → Original | Matched → Matched |
|---|---:|---:|---:|---:|
| MFCC + LR | 1.000 / 0.995 | 0.553 / 0.667 | 0.953 / 0.917 | 0.764 / 0.721 |
| Log-Mel CNN | 1.000 / 1.000 | 0.595 / 0.667 | 0.738 / 0.719 | 0.875 / 0.793 |
| Frozen AST + LR | 0.982 / 0.935 | 0.957 / 0.816 | 0.967 / 0.901 | **0.963 / 0.894** |
| Fine-tuned AST | 0.965 / 0.892 | 0.941 / 0.798 | 0.933 / 0.863 | 0.937 / 0.860 |

![ROC-AUC, F1 and false positive rates across training and test conditions](results/codec_matched_training_pilot/figures/four_way_performance.png)

Matched processing applies 16 kHz mono conversion, a 7 kHz low-pass filter and a 64 kbps MP3 encode/decode cycle to each window. It controls some acoustic differences. Earlier compression and recording history can still be audible to a model.

With matched training and testing, Frozen AST correctly classified **97/104 human** and **89/103 generated** recordings (89.9% accuracy). Human false-positive rates were 6.7% for Frozen AST, 10.6% for fine-tuned AST, 41.3% for CNN and 66.3% for MFCC.

[All metrics and counts](results/codec_matched_training_pilot/four_way_comparison.csv) · [Confusion matrices](results/codec_matched_training_pilot/figures/four_way_confusion_matrices.png) · [Pilot](results/pilot/metrics/performance.csv) · [Expanded](results/standard/metrics/performance.csv)

### Cross-generator generalization

In the Expanded experiment, both directions use the same 299 human test tracks. Training and threshold selection exclude the held-out generator.

![Frozen AST ROC-AUC and F1 in both transfer directions for Pilot and Expanded](docs/figures/frozen-ast-cross-generator.png)

**Suno → Udio** achieved 0.987 ROC-AUC but only 0.367 F1. At the Suno validation threshold of 0.862496, the model missed 93 Udio tracks and made zero false positives. **Udio → Suno** reached 0.999638 ROC-AUC and 0.979 F1 at 0.486975, with four misses and one false positive. The 1.000 shown in the figure is rounded. [Transfer results](results/standard/metrics/cross_generator.csv)

### Why can ROC-AUC equal one while F1 equals zero?

![Pilot CNN score distributions on clean and cropped clips with the original validation threshold](docs/figures/cnn-score-distributions.png)

After a one-second center crop and zero-padding, the highest human score was 0.5078 and the lowest AI score was 0.5625. Every AI track still ranked above every human track, so ROC-AUC stayed at 1.000. Even the **highest** AI score, 0.65625, fell below the fixed threshold of 0.796875. With no positive decisions, AI-class F1 fell from 1.000 to 0.000. Adding noise at 30 dB SNR also drove F1 to zero and reduced ROC-AUC to 0.693.

[Per-track crop scores](results/pilot/predictions/robustness/cnn_duration_1.csv) · [All perturbations](results/pilot/metrics/robustness.csv) · [Additional figures and findings](docs/findings.md)

## Data and models

| Source | Recordings | Pilot | Expanded |
|---|---|---:|---:|
| [FMA Small](https://github.com/mdeff/fma) | Human | 519 | 1,497 |
| [SONICS](https://huggingface.co/datasets/awsaf49/sonics) | Suno, Udio | 400 | 1,200 |
| [FakeMusicCaps](https://doi.org/10.5281/zenodo.15063698) | AudioLDM2, MusicGen, MusicLDM, Mustango, Stable Audio Open | 117 | 300 |
| **Total** | **Seven generators and a human cohort** | **1,036** | **2,997** |

Expanded yielded 5,694 ten-second windows. Each run split tracks **before segmentation**, grouping artists, prompts, shared source IDs and exact duplicates. Evaluation averages window scores per track. All Pilot tracks reappear in Expanded, with new split assignments. The two runs therefore share observations. [Dataset card](docs/dataset_card.md)

| Detector | Input and classifier | Trainable parameters |
|---|---|---:|
| MFCC + logistic regression | 52 standardized acoustic statistics | 53 |
| Log-Mel CNN | 64 Mel bands, four convolutional blocks, global average pooling | 78,993 |
| Frozen AST + logistic regression | 768-dimensional AudioSet embeddings and a linear probe | 769 |
| Fine-tuned AST | Final Transformer block, final layer normalization and a binary head | 7,090,177 |

The 769 parameters count only the linear probe. Both AST variants use a pretrained [Audio Spectrogram Transformer](docs/references.md). The CNN and partially fine-tuned AST use AdamW and weighted binary cross-entropy. [Model card](docs/model_card.md) · [Implementation](src/music_detector/models.py)

## Quick start

Use Git and Python 3.12 or 3.13. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) with `python -m pip install uv` if needed. Run all commands from the repository root after cloning.

```bash
git clone https://github.com/chengvicky02-lgtm/human-or-machine.git
cd human-or-machine
uv sync --locked --extra cpu --extra demo
uv run --locked --extra cpu --extra demo python scripts/install_runtime.py
uv run --locked --extra cpu --extra demo python -m music_detector.cli --device cpu demo
```

Open [127.0.0.1:7860](http://127.0.0.1:7860/) on the same machine. The installer verifies the [runtime archive](https://github.com/chengvicky02-lgtm/human-or-machine/releases/download/runtime-v1/human-or-machine-runtime-v1.zip) against the [pinned SHA-256 manifest](configs/runtime-v1.json) before installing eight detector checkpoints. Use only trusted weights. The first AST prediction downloads the [fixed AudioSet base](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902) from Hugging Face. The two tuned checkpoints contain only the trained layers.

<details>
<summary>NVIDIA CUDA, offline installation and automated tests</summary>

For a compatible NVIDIA driver on Windows or Linux, the CUDA profile uses PyTorch 2.8 with CUDA 12.8.

```bash
uv sync --locked --extra cuda --extra demo
uv run --locked --extra cuda --extra demo python scripts/install_runtime.py
uv run --locked --extra cuda --extra demo python -m music_detector.cli demo
```

With a pre-downloaded ZIP, append `--archive /path/to/human-or-machine-runtime-v1.zip` to the installer command. See [base model setup](docs/reproduction.md#reproduce-the-codec-comparison) for the three AST files needed offline.

```bash
uv run --locked --extra cpu --extra demo pytest -q
```

Use `--extra cuda` in place of `--extra cpu` to test a CUDA installation. Tests use the saved experiment tables and require no dataset downloads.

</details>

## Reproduction and project structure

The [reproduction guide](docs/reproduction.md) covers acquisition, training, held-out evaluation, perturbations, codec matching and deployment checks. A [recorded parity test](results/deployment_verification/gradio_parity.json) matched all 64 web and offline decisions across eight tracks, four models and two training versions. This checks pipeline consistency. Classification accuracy is measured separately against the track labels.

- [Source](src/music_detector/) and [scripts](scripts/) implement the detector, Gradio app and experiments.
- [Configs](configs/) and [selection receipts](manifests/) record the run settings and data selection.
- [Results](results/) contain metrics, predictions, thresholds and run metadata. [Tests](tests/) check the protocol and recorded results.

## Limitations and attribution

The human and generated samples came from different corpora. A perfect clean score can reflect recording or encoding shortcuts. The experiments cannot isolate the cues learned by the CNN. The modest sample size, overlapping runs, generator shifts and limited external validation restrict generalization. Scores are uncalibrated. **This research prototype cannot establish the authorship of a recording.**

The project includes no source music. Review the [dataset terms](docs/dataset_card.md) and [AST notice](docs/third_party/AST-LICENSE.txt) before reuse. No commercial rights to the underlying recordings are implied.

**Xinzhe Cheng** · Columbia University · Deep Learning Final Project

*Human or Machine? Evaluating the Robustness and Generalization of AI-Generated Music Detectors*

[References](docs/references.md) · [Coding agent development log](docs/agent_log.md)
