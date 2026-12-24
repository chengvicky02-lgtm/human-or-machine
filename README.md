# Human or Machine?

This research project compares acoustic features, a small CNN, and pretrained audio representations for AI-generated music detection. It evaluates models on group-disjoint tracks, held-out generators, and audio processed with common playback and editing transformations.

Start with [final report materials](FINAL_REPORT_MATERIALS.md), the [technical walkthrough](docs/PROJECT_WALKTHROUGH.md), and the [experiment audit](docs/EXPERIMENT_AUDIT.md). The submission ZIP includes historical results and project-trained checkpoints. Those artifacts live in ignored directories, so a Git-only checkout needs the submission artifacts or a deliberate reproduction run. The ZIP includes Git history with neutralized personal author metadata. Historical run IDs map to the shipped commits in `docs/SUBMISSION_HISTORY_MAP.csv`.

## Install

Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/) are required. FFmpeg for the MP3 robustness experiment ships with the Python environment. Run from the repository root.

~~~powershell
uv sync --locked --extra cuda --extra demo
~~~

Use the PyTorch 2.8.0 CUDA 12.8 profile for compatible NVIDIA drivers on Windows or Linux. For CPU or Apple MPS, replace `--extra cuda` with `--extra cpu` in the commands below. Detection selects CUDA, MPS, or CPU after testing availability. To force a backend, supply `--device cpu` before the subcommand.

## Acquire and validate

~~~powershell
uv run --locked --extra cuda --extra demo python -m music_detector.acquire --replay manifests/pilot_selection.csv
uv run --locked --extra cuda --extra demo music-detector prepare data/research/inventory.csv
uv run --locked --extra cuda --extra demo music-detector validate
uv run --locked --extra cuda --extra demo pytest -q
uv run --locked --extra cuda --extra demo music-detector --out results/verification smoke
~~~

The first command uses HTTP byte ranges for selected ZIP members and checks every file against the saved selection receipt. This is the exact data acquisition route. Keep the raw data local. The last command is an optional training smoke test and writes separate artifacts. See the [dataset card](docs/dataset_card.md) for provenance. A historical archive can fail or rate-limit requests. Exact replay requires the recorded members to be accessible.

## Reproduce training and evaluation in a separate checkout

The commands below write to the selected results directory. Run them in a separate checkout to retain the submission's historical files.

~~~powershell
uv run --locked --extra cuda --extra demo music-detector train
uv run --locked --extra cuda --extra demo music-detector cross --models mfcc cnn frozen_ast tuned_ast
uv run --locked --extra cuda --extra demo music-detector robustness --full --models mfcc cnn frozen_ast tuned_ast
uv run --locked --extra cuda --extra demo music-detector augmentation
uv run --locked --extra cuda --extra demo music-detector audit
uv run --locked --extra cuda --extra demo music-detector figures --umap
~~~

The Pilot uses one central window per track. The Expanded profile uses up to two nonoverlapping windows. Its recorded cross-generator experiment covers MFCC and Frozen AST. The training command fits all five models in each profile.

~~~powershell
uv run --locked --extra cuda --extra demo python -m music_detector.acquire --replay manifests/standard_selection.csv --root data/standard --storage data/research
uv run --locked --extra cuda --extra demo music-detector --config configs/standard.toml --manifest data/standard/manifest.csv --out results/standard prepare data/standard/inventory.csv
uv run --locked --extra cuda --extra demo music-detector --config configs/standard.toml --manifest data/standard/manifest.csv --out results/standard validate
uv run --locked --extra cuda --extra demo music-detector --config configs/standard.toml --manifest data/standard/manifest.csv --out results/standard train
uv run --locked --extra cuda --extra demo music-detector --config configs/standard.toml --manifest data/standard/manifest.csv --out results/standard cross --models mfcc frozen_ast
uv run --locked --extra cuda --extra demo music-detector --config configs/standard.toml --manifest data/standard/manifest.csv --out results/standard audit
uv run --locked --extra cuda --extra demo music-detector --config configs/standard.toml --manifest data/standard/manifest.csv --out results/standard figures --umap
uv run --locked --extra cuda --extra demo python scripts/check_musiccaps_captions.py data/research/manifest.csv data/standard/manifest.csv
~~~

## Model weights and Gradio

The final submission archive carries project-trained weights and validation thresholds in `results/pilot/checkpoints`, `results/standard/checkpoints`, and `results/codec_matched_training_pilot/checkpoints`. A Git-only checkout can restore these artifacts from the ZIP. The AST code loads `model.safetensors`, `config.json`, and `preprocessor_config.json` from `data/pretrained/ast` or the directory passed to `--ast-path`. If the weights are absent, it fetches the [pinned AudioSet checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902). The archive carries the two AST config files. Both fine-tuned AST weights are overlays on that base.

~~~powershell
uv run --locked --extra cuda --extra demo python -m music_detector.cli demo
uv run --locked --extra cpu --extra demo python -m music_detector.cli --device cpu demo
~~~

Gradio binds to [127.0.0.1:7860](http://127.0.0.1:7860/). **Matched Audio Training · Frozen AST + Logistic Regression** is the default when the matched run is present. Both training versions have MFCC + Logistic Regression, Log-Mel CNN, Frozen AST + Logistic Regression, and Fine-tuned AST. Compare mode uses all available models in the selected version.

The Detector opens with Human and AI examples from the verified Pilot test set and a side-by-side score comparison. The Canvas ZIP includes their exact 10-second evaluation excerpts with source credits. Both excerpts can be played, and each has a waveform, spectrogram, and segment score.

- **Original Training** uses the original Pilot pipeline and each descriptor’s validation threshold. Pass `--out results/standard` before `demo` to use Expanded checkpoints for Original Training.
- **Matched Audio Training** uses its own checkpoint and matched-validation threshold for every model. Each analysis window follows the recorded 16 kHz mono, 7 kHz low-pass, 64 kbps MP3 encode/decode chain and returns to the native 24 kHz feature pipeline before padding. AST then uses its 16 kHz input path. The default matched Frozen AST threshold is `0.4799314050351895`. Pass `demo --matched-out PATH` to set the matched run directory explicitly.

Research reads the [four-way comparison CSV](results/codec_matched_training_pilot/four_way_comparison.csv) for both training versions crossed with both offline test conditions. Common audio handling controls some properties while source bias and earlier encoding history can persist. Models output AI-generation scores. The detector is a research prototype.

For programmatic use, `/analyze_track` takes the upload, model ID, compare-all flag, and training version (`original` or `matched`). The legacy `/analyze` endpoint retains the original audio pipeline and its three arguments. To check the current workspace against the two corresponding archived prediction sets, restore the Pilot audio, start Gradio, and run:

~~~powershell
uv run --locked --extra cuda --extra demo python scripts/verify_deployment_consistency.py --out results/deployment_verification/local_parity.json
~~~

See the [saved deployment comparison](results/deployment_verification/gradio_parity.json) and [deployment screenshots](docs/demo_screenshots/).

## Optional paired codec sensitivity replay

The final delivery ran a combined 16 kHz mono, 7 kHz low-pass, and 64 kbps MP3 treatment on the same 207 Pilot test tracks using the four saved audio models. Saved clean predictions provided the paired baseline. This script requires the replayed local data, saved Pilot artifacts, and local pinned AST base weights. Recorded performance uses CUDA bfloat16. Choose a new output path when intentionally repeating this optional experiment.

~~~powershell
uv run --locked --extra cuda --extra demo python scripts/evaluate_codec_sensitivity.py --out results/codec_sensitivity_replay
~~~

## Evaluation protocol

- The unit of sampling is the original track or source clip. Splits use SONICS prompt IDs, MusicCaps source IDs, FMA artist IDs, and exact byte and decoded-PCM duplicate groups. Clips are cut after splits are assigned.
- Audio is decoded with libsndfile, mixed to mono, and resampled to 24 kHz for waveform transforms and acoustic features. AST gets 16 kHz with its official feature extractor. Short windows are right-zero-padded. Track scores average the clip scores. On the one-window pilot, clip and track scores coincide by design.
- Logistic regression scaling and fitting use training data. Validation selects LR regularization, neural checkpoints, and the F1-maximizing threshold. Test metrics retain that threshold. PR-AUC is reported as average precision. Group bootstrapping supplies 95% percentile intervals for in-distribution track ROC-AUC.
- Cross-generator training holds out the target generator from fitting and validation and reuses the same held-out human panel. Matched-budget comparisons use the same number of AI and human tracks in single- and two-generator training.
- Robustness uses the same test tracks and checkpoints for each treatment. MP3 uses actual FFmpeg encoding and decoding. Short-duration tests center-crop within the original window and zero-pad for fixed input shapes. Additive noise is scaled to the requested SNR without waveform clipping.
- The augmentation comparison uses identical model architecture, initialization seed, epoch budget and selection rules. Its training clips receive one reproducible random draw from the configured perturbations. Validation and test clips use the same evaluation conditions for both runs.

## Local outputs

`results/pilot` and `results/standard` include checkpoints, metrics, predictions, environment and configuration records, and figures. `data/research` and `data/standard` contain the exact manifests and acquisition metadata. The archive includes an allowlisted copy of those non-audio artifacts. Derived evidence and source links are indexed in [final report materials](FINAL_REPORT_MATERIALS.md).
