# Reproducing the experiments

For the local app, follow the [README](../README.md). The archived [Pilot](../results/pilot/metrics/performance.csv), [Expanded](../results/standard/metrics/performance.csv) and [four-way](../results/codec_matched_training_pilot/four_way_comparison.csv) tables can be inspected without audio or training. To check the deployed models against the archived predictions, complete the setup and Pilot data steps, then skip to [deployment parity](#deployment-parity).

## Isolate the run

Run these PowerShell commands from the repository root with [uv](https://docs.astral.sh/uv/) and Python 3.12 or 3.13. Start with an unused worktree path. Keep this shell open so the argument arrays remain available. The commands write new experiment outputs and feature caches under `data/`. Omitting `--out` from a training command can overwrite the published Pilot files.

```powershell
git worktree add --detach ../hom-replay HEAD
Set-Location ../hom-replay
uv sync --locked --extra cuda --extra demo
$run = @('run', '--locked', '--extra', 'cuda', '--extra', 'demo')
uv @run pytest -q
```

The recorded runs used Python 3.13.13, PyTorch 2.8.0 and CUDA 12.8 on Windows. For CPU tests or ordinary inference, replace `cuda` with `cpu` in both setup lines. The paired codec scripts require CUDA with bfloat16 support. Hardware, decoder builds and floating-point precision can affect scores.

## Restore the selected tracks

Check the [dataset terms](dataset_card.md) before obtaining audio. Use only material you are authorized to access and keep it local. FMA licenses vary by track. SONICS and FakeMusicCaps specify noncommercial use. The receipts identify archive members and their SHA-256 digests. Replay verifies existing local files and retrieves missing members from the upstream archives. Rate limits, unavailable members or missing HTTP range support can interrupt replay. Substituting tracks changes the experiment.

### Pilot

```powershell
uv @run python -m music_detector.acquire --replay manifests/pilot_selection.csv
uv @run music-detector prepare data/research/inventory.csv
uv @run music-detector validate
```

### Expanded

The Expanded receipt reuses all 1,036 Pilot tracks. It stores additional audio in the same raw directory and builds its own manifest.

```powershell
uv @run python -m music_detector.acquire --replay manifests/standard_selection.csv --root data/standard --storage data/research
$expanded = @('--config', 'configs/standard.toml', '--manifest', 'data/standard/manifest.csv', '--out', 'data/replay/standard', '--cache', 'data/replay/features')
uv @run music-detector @expanded prepare data/standard/inventory.csv
uv @run music-detector @expanded validate
uv @run python scripts/check_musiccaps_captions.py data/research/manifest.csv data/standard/manifest.csv
```

The caption check uses a pinned Google MusicCaps metadata file. Compare `track_id`, `split` and checksums against the saved tables before fitting.

| Profile | Train | Validation | Test | Ten-second windows |
| --- | ---: | ---: | ---: | ---: |
| [Pilot](../results/pilot/dataset.csv) | 621 | 208 | 207 | 1,036 |
| [Expanded](../results/standard/dataset.csv) | 1,799 | 599 | 599 | 5,694 |

Each profile groups FMA artists, SONICS prompt IDs, MusicCaps source IDs and exact file or decoded PCM duplicates before segmentation. A track can change partitions across profiles. The two runs share data and cannot establish independent replication.

## Train and evaluate

The [Pilot](../configs/pilot.toml) profile uses one centered window. [Expanded](../configs/standard.toml) uses up to two non-overlapping windows. Both use seed 42. Training fits the four audio models and a metadata control. The AST loader obtains the [pinned AudioSet base](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902) on first use. If you plan to run the codec comparison, stage the local copy described below before training to avoid an extra download.

```powershell
$pilot = @('--out', 'data/replay/pilot', '--cache', 'data/replay/features')
uv @run music-detector @pilot train
uv @run music-detector @pilot cross --models mfcc cnn frozen_ast tuned_ast
uv @run music-detector @pilot robustness --full --models mfcc cnn frozen_ast tuned_ast
uv @run music-detector @pilot augmentation
uv @run music-detector @pilot audit
uv @run music-detector @pilot figures --umap

uv @run music-detector @expanded train
uv @run music-detector @expanded cross --models mfcc frozen_ast
uv @run music-detector @expanded audit
uv @run music-detector @expanded figures --umap
```

Inspect each run's `metrics/`, `predictions/` and `checkpoints/`. Scores are averaged by track. Validation average precision selects regularization or a neural checkpoint. Validation track F1 selects the threshold, with ties going to the highest cutoff. Holdout tests exclude the target generator from fitting and validation. The fixed human test panel makes the two transfer directions comparable within each profile.

## Reproduce the codec comparison

The two codec scripts require these three files in `data/pretrained/ast`, even if the base model already exists in the Hugging Face cache.

```powershell
uv @run hf download MIT/ast-finetuned-audioset-10-10-0.4593 config.json preprocessor_config.json model.safetensors --revision f826b80d28226b62986cc218e5cec390b1096902 --local-dir data/pretrained/ast
Get-FileHash data/pretrained/ast/model.safetensors -Algorithm SHA256
```

The expected SHA-256 is `ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d`.

Run the full Pilot `train` command above first. Retain its original features, AST inputs and CUDA embeddings. Use fresh output and matched-cache directories. The sensitivity step reuses the clean test scores and evaluates the original models on the same 207 windows after treatment. The retraining step uses the same manifest, treatment script and FFmpeg build as the sensitivity step. It fits on treated training audio, selects thresholds on treated validation audio and evaluates both test conditions.

```powershell
uv @run python scripts/evaluate_codec_sensitivity.py --saved data/replay/pilot --out data/replay/sensitivity
uv @run python scripts/train_codec_matched_pilot.py --saved data/replay/pilot --sensitivity data/replay/sensitivity --original-cache data/replay/features --matched-cache data/replay/matched-features --out data/replay/matched
uv @run python scripts/plot_codec_matched_training.py --run data/replay/matched
```

The first script has a 180-second default budget, adjustable with `--budget-seconds`. The last script checks the validation thresholds and eight new prediction files before plotting. Compare `data/replay/matched/four_way_comparison.csv` with the [archived 16 rows](../results/codec_matched_training_pilot/four_way_comparison.csv). Each window passes through 16 kHz mono, a 7 kHz low-pass filter and a 64 kbps MP3 round trip. Prior encoding history and source differences can persist.

## Deployment parity

This check targets the **archived Pilot models**. Restore the Pilot data above, then start the app from the isolated worktree using the default checkpoint paths.

```powershell
uv run --locked --extra cuda --extra demo python scripts/install_runtime.py
uv run --locked --extra cuda --extra demo music-detector demo
```

In another terminal at the same worktree root, choose an unused output filename.

```powershell
uv run --locked --extra cuda --extra demo python scripts/verify_deployment_consistency.py --url http://127.0.0.1:7860 --out data/replay/parity.json
```

The verifier checks the source hashes, window boundaries, matched waveform bytes, thresholds, classifications and scores for eight held-out tracks across four models and two training versions. The [recorded run](../results/deployment_verification/gradio_parity.json) passed all 64 comparisons at an absolute score tolerance of `1e-5`. This measures agreement between the web and offline pipelines. Detection accuracy requires a separate comparison to the track labels.
