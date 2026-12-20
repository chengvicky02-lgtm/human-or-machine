# Human or Machine?

This research project compares acoustic features, a small CNN, and pretrained audio representations for AI-generated music detection. It evaluates models on group-disjoint tracks, held-out generators, and audio processed with common playback and editing transformations.

## Install

Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/) are required. FFmpeg for the MP3 robustness experiment ships with the Python environment. Run from the repository root.

~~~powershell
uv sync --locked --extra cuda --extra demo
~~~

Use the [CUDA 12.8 PyTorch profile](https://pytorch.org/blog/pytorch-2-7/) for compatible NVIDIA drivers on Windows or Linux. For CPU or Apple MPS, replace `--extra cuda` with `--extra cpu` in the commands below. Detection selects CUDA, MPS, or CPU after testing availability. To force a backend, supply `--device cpu` before the subcommand.

## Acquire and validate

~~~powershell
uv run --locked --extra cuda --extra demo python -m music_detector.acquire --human 520 --per-generator 200 --caps-per-generator 24 --workers 8
uv run --locked --extra cuda --extra demo music-detector prepare data/research/inventory.csv
uv run --locked --extra cuda --extra demo music-detector validate
uv run --locked --extra cuda --extra demo pytest -q
uv run --locked --extra cuda --extra demo music-detector --out results/verification smoke
~~~

The first command uses HTTP byte ranges for selected ZIP members. Its seed, quotas and successful files are recorded in the local inventory. The inventory and trained outputs are locally available after the delivered run. See the [dataset card](docs/dataset_card.md) for primary sources and interpretation. Keep the raw data local. The smoke command runs one epoch on at most three real tracks per generator per split and writes its artifacts separately.

For the exact pilot selection, replace the first command with the following. Each file is checked against the published selection receipt before preparing the split.

~~~powershell
uv run --locked --extra cuda --extra demo python -m music_detector.acquire --replay manifests/pilot_selection.csv
~~~

## Train and evaluate

~~~powershell
uv run --locked --extra cuda --extra demo music-detector train
uv run --locked --extra cuda --extra demo music-detector cross
uv run --locked --extra cuda --extra demo music-detector robustness --full
uv run --locked --extra cuda --extra demo music-detector augmentation
uv run --locked --extra cuda --extra demo music-detector audit
uv run --locked --extra cuda --extra demo music-detector figures --umap
uv run --locked --extra cuda --extra demo music-detector demo
~~~

The AST code uses one [pinned AudioSet AST checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902). It loads the delivered local copy in `data/pretrained/ast` or downloads that revision from Hugging Face. The demo runs on [127.0.0.1:7860](http://127.0.0.1:7860/) and reads local trained checkpoints.

`configs/pilot.toml` uses one central window per track during evaluation. Use `--config configs/standard.toml --out results/standard` before the subcommand for a longer two-window experiment. For a larger initial sample, for example, request 1,500 human tracks, 600 tracks per SONICS generator, and 60 per FakeMusicCaps generator. The archive servers can rate-limit large sampling runs. `--models` selects a subset for the train, cross, and robustness subcommands. Use the same profile and manifest for comparisons in one output directory.

The delivered expanded run uses the exact 2,997-file selection in `manifests/standard_selection.csv`.

~~~powershell
uv run --locked --extra cuda --extra demo python -m music_detector.acquire --replay manifests/standard_selection.csv --root data/standard --storage data/research
uv run --locked --extra cuda --extra demo music-detector --config configs/standard.toml --manifest data/standard/manifest.csv --out results/standard prepare data/standard/inventory.csv
uv run --locked --extra cuda --extra demo music-detector --config configs/standard.toml --manifest data/standard/manifest.csv --out results/standard train
uv run --locked --extra cuda --extra demo python scripts/check_musiccaps_captions.py data/research/manifest.csv data/standard/manifest.csv
~~~

## Evaluation protocol

- The unit of sampling is the original track or source clip. Splits use SONICS prompt IDs, MusicCaps source IDs, FMA artist IDs, and exact byte and decoded-PCM duplicate groups. Clips are cut after splits are assigned.
- Audio is decoded with libsndfile, mixed to mono, and resampled to 24 kHz for waveform transforms and acoustic features. AST gets 16 kHz with its official feature extractor. Short windows are right-zero-padded. Track scores average the clip scores. On the one-window pilot, clip and track scores coincide by design.
- Logistic regression scaling and fitting use training data. Validation selects LR regularization, neural checkpoints, and the F1-maximizing threshold. Test metrics retain that threshold. PR-AUC is reported as average precision. Group bootstrapping supplies 95% percentile intervals for in-distribution track ROC-AUC.
- Cross-generator training holds out the target generator from fitting and validation and reuses the same held-out human panel. Matched-budget comparisons use the same number of AI and human tracks in single- and two-generator training.
- Robustness uses the same test tracks and checkpoints for each treatment. MP3 uses actual FFmpeg encoding and decoding. Short-duration tests center-crop within the original window and zero-pad for fixed input shapes. Additive noise is scaled to the requested SNR without waveform clipping.
- The augmentation comparison uses identical model architecture, initialization seed, epoch budget and selection rules. Its training clips receive one reproducible random draw from the configured perturbations. Validation and test clips use the same evaluation conditions for both runs.

## Local outputs

`results/pilot` includes checkpoints, metrics as CSV and JSON, predictions, environment and configuration records, and figures in PNG and PDF. `data/research` contains the exact manifest, acquisition report, and decode failures. Feature caches remain in `data/features`. See [experiment findings](docs/findings.md), [model card](docs/model_card.md), [coding-agent log](docs/agent_log.md), and [prior work](docs/research_notes.md) for interpretation.
