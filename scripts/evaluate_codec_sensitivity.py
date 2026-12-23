"""Evaluate a shared low-pass and MP3 chain on the saved Pilot test panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import os
import subprocess
import tempfile
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, firwin
import torch

from music_detector.audio import AST_RATE, NATIVE, load_audio, make_segments, mel_and_mfcc, padded, resample
from music_detector.data import file_digest, read_manifest
from music_detector.metrics import metrics
from music_detector.models import ASTDetector, AST_ID, AST_REV, ast_extractor, device_for, load_model, raw_predict

FILTER_RATE = 16000
FILTER_CUTOFF = 7000
FILTER_TAPS = 321
BITRATE_KBPS = 64
TREATMENT = "mono16k_lowpass7k_mp3_64kbps"
MODELS = ("mfcc", "cnn", "frozen_ast", "tuned_ast")
METRIC_NAMES = ("roc_auc", "f1", "recall", "false_positive_rate")


def matched_transform(wave, path):
    filtered = fftconvolve(resample(wave, NATIVE, FILTER_RATE), FILTER, mode="same")
    codec_input = np.asarray(filtered, dtype="<f4")
    common = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"]
    subprocess.run(
        common + ["-f", "f32le", "-ar", str(FILTER_RATE), "-ac", "1", "-i", "pipe:0",
                  "-map_metadata", "-1", "-c:a", "libmp3lame", "-b:a", f"{BITRATE_KBPS}k", str(path)],
        input=codec_input.tobytes(), capture_output=True, check=True, timeout=12,
    )
    status = subprocess.run(
        common + ["-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(FILTER_RATE), "pipe:1"],
        capture_output=True, check=True, timeout=12,
    )
    decoded = np.frombuffer(status.stdout, dtype="<f4")
    if len(decoded) != len(codec_input) or not np.isfinite(decoded).all():
        raise ValueError(f"Unexpected MP3 round-trip length or non-finite audio for {path.name}")
    return resample(decoded, FILTER_RATE, NATIVE)


def summarize(name, transformed_scores, test, saved, history, folder):
    descriptor = json.loads((saved / "checkpoints" / f"{name}.json").read_text(encoding="utf-8"))
    threshold = descriptor["threshold"]
    keys = ["track_id", "label", "generator", "dataset_source"]
    base = pd.read_csv(saved / "predictions" / f"{name}_tracks.csv", float_precision="round_trip")
    paired = test[keys].merge(base[keys + ["score"]], on=keys, how="left", validate="one_to_one")
    if paired.score.isna().any() or len(base) != len(paired):
        raise ValueError(f"Saved baseline does not match the transformed test panel for {name}")
    # The Pilot used one window per track, so its neural score retained FP32 semantics.
    paired["score"] = paired.score.astype(np.float32) if name in {"cnn", "tuned_ast"} else paired.score
    control = metrics(paired, threshold)
    saved_row = history.set_index("model").loc[name]
    for key in (*METRIC_NAMES, "threshold", "n", "tp", "tn", "fp", "fn"):
        if not np.isclose(control[key], saved_row[key], atol=1e-12, rtol=0):
            raise ValueError(f"{name}: saved clean predictions disagree with the saved {key}")
    treated = paired.assign(score=transformed_scores)
    result = metrics(treated, threshold)
    pairs_path = folder / f"{name}_paired_tracks.csv"
    paired.rename(columns={"score": "clean_score"}).assign(
        matched_score=treated.score, threshold=threshold,
        clean_prediction=(paired.score >= threshold).astype(int),
        matched_prediction=(treated.score >= threshold).astype(int),
    ).to_csv(pairs_path, index=False)
    records = [dict(model=name, condition=label, **row)
               for label, row in (("saved_clean", control), (TREATMENT, result))]
    changes = {key: result[key] - control[key] for key in METRIC_NAMES}
    print(f"{name}: {', '.join(f'{key}={result[key]:.6f}' for key in METRIC_NAMES)}", flush=True)
    return records, dict(model=name, **changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/research/manifest.csv"))
    parser.add_argument("--saved", type=Path, default=Path("results/pilot"))
    parser.add_argument("--ast-path", type=Path, default=Path("data/pretrained/ast"))
    parser.add_argument("--out", type=Path, default=Path("results/codec_sensitivity_pilot"))
    parser.add_argument("--budget-seconds", type=int, default=180)
    args = parser.parse_args()

    start = perf_counter()
    gpu = device_for("auto")
    if gpu.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Matched evaluation uses the Pilot's CUDA bfloat16 inference path")
    if not (args.ast_path / "model.safetensors").is_file():
        raise FileNotFoundError("Cache the pinned upstream AST checkpoint before starting this evaluation")
    torch.set_num_threads(4)
    run = json.loads((args.saved / "run.json").read_text(encoding="utf-8"))
    manifest_sha = file_digest(args.manifest)
    if manifest_sha != run["manifest_sha256"] or run["pretrained"]["revision"] != AST_REV:
        raise ValueError("Manifest or pretrained AST revision differs from the saved Pilot run")
    cfg = run["config"]
    if (cfg["clips_per_track"], cfg["segment_seconds"]) != (1, 10):
        raise ValueError("Expected the saved one-window, ten-second Pilot")
    test = read_manifest(args.manifest).query("split == 'test'").reset_index(drop=True)
    offsets = pd.read_csv(args.saved / "predictions" / "cnn_clips.csv").set_index("track_id")["offset_seconds"]
    history = pd.read_csv(args.saved / "metrics" / "performance.csv", float_precision="round_trip")
    if len(test) != 207 or not test.track_id.is_unique or set(test.track_id) != set(offsets.index):
        raise ValueError("Expected precisely the original 207 held-out tracks")

    def check_budget():
        if perf_counter() - start > args.budget_seconds:
            raise TimeoutError("Matched evaluation exceeded its time budget; no completed run was published")

    def prepare(item, temporary):
        index, row = item
        check_budget()
        waveform, rate = load_audio(row.file_path)
        [(offset, window)] = make_segments(waveform, rate, cfg["segment_seconds"], 1)
        if abs(offset - offsets.at[row.track_id]) > 1e-8 or len(window) != 10 * NATIVE:
            raise ValueError(f"Unexpected source window for {row.track_id}")
        matched = padded(matched_transform(window, temporary / f"{index}.mp3"), 10 * NATIVE)
        return (*mel_and_mfcc(matched), resample(matched, NATIVE, AST_RATE))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix="codec-match-") as scratch:
        folder = Path(scratch)
        with tempfile.TemporaryDirectory(dir=folder) as temporary, ThreadPoolExecutor(4) as pool:
            prepared = list(pool.map(lambda item: prepare(item, Path(temporary)), enumerate(test.itertuples(index=False))))
        print(f"Transformed {len(prepared)} clips in {perf_counter() - start:.1f}s", flush=True)
        check_budget()
        mel, mfcc, ast_audio = map(np.stack, zip(*prepared))
        del prepared
        scores = {}
        scores["mfcc"] = load_model("mfcc", args.saved / "checkpoints", gpu, args.ast_path).predict_proba(mfcc)[:, 1]
        cnn = load_model("cnn", args.saved / "checkpoints", gpu, args.ast_path)
        scores["cnn"] = raw_predict(cnn, mel, gpu, 64)
        del mel, mfcc, cnn
        extractor = ast_extractor(args.ast_path)
        def fbank(wave):
            check_budget()
            return extractor(wave, sampling_rate=AST_RATE, return_tensors="np")["input_values"][0]
        with ThreadPoolExecutor(4) as pool:
            inputs = np.stack(list(pool.map(fbank, ast_audio))).astype(np.float16)
        del ast_audio
        print(f"AST features ready at {perf_counter() - start:.1f}s", flush=True)
        check_budget()
        frozen = ASTDetector(args.ast_path).to(gpu).eval()
        embedded = raw_predict(frozen, inputs, gpu, cfg["ast_batch"] * 2, embed=True)
        scores["frozen_ast"] = load_model(
            "frozen_ast", args.saved / "checkpoints", gpu, args.ast_path
        ).predict_proba(embedded)[:, 1]
        del frozen, embedded
        gc.collect()
        torch.cuda.empty_cache()
        check_budget()
        tuned = load_model("tuned_ast", args.saved / "checkpoints", gpu, args.ast_path)
        scores["tuned_ast"] = raw_predict(tuned, inputs, gpu, cfg["ast_batch"])
        check_budget()

        records, changes = [], []
        for name in MODELS:
            rows, delta = summarize(name, scores[name], test, args.saved, history, folder)
            records.extend(rows)
            changes.append(delta)
        pd.DataFrame(records).to_csv(folder / "metrics.csv", index=False)
        pd.DataFrame(changes).to_csv(folder / "matched_minus_clean.csv", index=False)
        ffmpeg_version = subprocess.check_output([FFMPEG, "-version"], text=True).splitlines()[0]
        details = {
            "manifest_sha256": manifest_sha,
            "clean_run_git_commit": run["git_commit"],
            "scope": "Saved Pilot test split; existing audio-only checkpoints and original validation thresholds",
            "human": int(test.label.eq(0).sum()),
            "ai": int(test.label.eq(1).sum()),
            "models": MODELS,
            "clean_predictions": "Saved baseline, not re-inferred",
            "matched_filter_rate_hz": FILTER_RATE,
            "matched_fir_cutoff_hz": FILTER_CUTOFF,
            "matched_fir_window": "Kaiser beta=8.6",
            "matched_fir_taps": FILTER_TAPS,
            "matched_channels": 1,
            "matched_mp3_bitrate_kbps": BITRATE_KBPS,
            "device": torch.cuda.get_device_name(gpu),
            "torch": torch.__version__,
            "ffmpeg": ffmpeg_version,
            "pretrained": {"id": AST_ID, "revision": AST_REV},
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "elapsed_seconds": round(perf_counter() - start, 2),
            "limit": "Common re-encoding cannot undo original encoding history or make the data sources independent of class.",
        }
        (folder / "protocol.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        folder.rename(args.out)


FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FILTER = firwin(FILTER_TAPS, FILTER_CUTOFF, window=("kaiser", 8.6), fs=FILTER_RATE).astype(np.float32)

if __name__ == "__main__":
    main()
