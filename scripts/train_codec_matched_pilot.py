"""Refit Pilot audio classifiers on the previously defined matched treatment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

from evaluate_codec_sensitivity import FFMPEG, MODELS, TREATMENT, matched_transform

import numpy as np
from numpy.lib.format import open_memmap
import pandas as pd
import torch

from music_detector.audio import AST_RATE, CACHE_VERSION, NATIVE, ORIGINAL, load_audio, load_features
from music_detector.audio import make_segments, mel_and_mfcc, padded, resample
from music_detector.data import file_digest, read_manifest
from music_detector.experiments import environment, indices, scored, verify_disjoint, write_csv, write_json
from music_detector.metrics import aggregate, by_group, metrics, threshold_for
from music_detector.models import AST_REV, cached_embeddings, device_for, fit, initialize
from music_detector.models import raw_predict, save_model


CORE_METRICS = ("roc_auc", "f1", "precision", "recall", "false_positive_rate", "accuracy",
                "tn", "fp", "fn", "tp", "n", "threshold")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_features(frame, cache_root, cfg, device):
    provenance = dict(version=CACHE_VERSION, identity=list(zip(frame.sample_id, frame.checksum)),
                      setting=ORIGINAL, seed=cfg["seed"], seconds=cfg["segment_seconds"],
                      count=cfg["clips_per_track"], ast=True, training_augment=False)
    key = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:24]
    cache = load_features(cache_root / key)
    cache["ast_input"] = np.load(cache["folder"] / f"ast_inputs_{AST_REV[:8]}.npy", mmap_mode="r")
    cache["embedding"] = np.load(
        cache["folder"] / f"embeddings_{AST_REV[:8]}_{device.type}.npy", mmap_mode="r"
    )
    if not cache["index"][["sample_id", "track_id"]].equals(frame[["sample_id", "track_id"]]):
        raise ValueError("Original cache order or identities differ from the saved Pilot manifest")
    return cache


def matched_features(rows, cfg, folder, scratch_root):
    folder.mkdir(parents=True)
    started = perf_counter()
    size = cfg["segment_seconds"] * NATIVE
    with tempfile.TemporaryDirectory(dir=scratch_root, prefix="pilot-matched-windows-") as encoded:
        temp = Path(encoded)

        def transform(record):
            index, row = record
            if file_digest(Path(row.file_path)) != row.checksum:
                raise ValueError(f"Raw audio checksum mismatch for {row.track_id}")
            audio, rate = load_audio(row.file_path)
            [(offset, window)] = make_segments(audio, rate, cfg["segment_seconds"], cfg["clips_per_track"])
            if abs(offset - row.offset_seconds) > 1e-9 or len(window) != size:
                raise ValueError(f"Window differs from the original full-length Pilot window for {row.track_id}")
            fixed = padded(matched_transform(window, temp / f"{index}.mp3"), size)
            return mel_and_mfcc(fixed) + (resample(fixed, NATIVE, AST_RATE),)

        records = enumerate(rows.itertuples(index=False))
        first = transform(next(records))
        arrays = [
            open_memmap(folder / f"{name}.npy", mode="w+", dtype=value.dtype, shape=(len(rows), *value.shape))
            for name, value in zip(("mel", "mfcc", "ast_audio"), first, strict=True)
        ]
        for array, value in zip(arrays, first, strict=True):
            array[0] = value
        with ThreadPoolExecutor(cfg["workers"]) as pool:
            for index, batch in enumerate(pool.map(transform, records), start=1):
                for array, value in zip(arrays, batch, strict=True):
                    array[index] = value
                if (index + 1) % 200 == 0:
                    print(f"Matched features: {index + 1}/{len(rows)} clips", flush=True)
        for array in arrays:
            array.flush()

    del arrays, array
    fields = ["clip_id", "sample_id", "track_id", "offset_seconds", "content_seconds"]
    write_csv(folder / "index.csv", rows[fields])
    print(f"Matched features complete: {len(rows)} clips in {perf_counter() - started:.1f}s", flush=True)
    return load_features(folder)


def prior_rows(saved, sensitivity, test, models):
    clean_rows = pd.read_csv(saved / "metrics/performance.csv", float_precision="round_trip").set_index("model")
    prior = pd.read_csv(sensitivity / "metrics.csv", float_precision="round_trip")
    key = ["track_id", "label", "generator", "dataset_source"]
    for model in models:
        pairs = pd.read_csv(sensitivity / f"{model}_paired_tracks.csv", float_precision="round_trip")
        panel = test[key].merge(pairs, on=key, how="left", validate="one_to_one")
        if len(pairs) != len(panel) or panel[["clean_score", "matched_score"]].isna().any().any():
            raise ValueError(f"Previous experiment and this test panel differ for {model}")
        descriptor = read_json(saved / "checkpoints" / f"{model}.json")
        threshold = descriptor["threshold"]
        conditions = (("original", "clean_score", clean_rows.loc[model]),
                      ("matched", "matched_score",
                       prior.loc[prior.model.eq(model) & prior.condition.eq(TREATMENT)].iloc[0]))
        for test_audio, column, previous in conditions:
            values = panel[column]
            if model in {"cnn", "tuned_ast"}:
                values = values.astype(np.float32)
            check = metrics(panel.assign(score=values), threshold)
            for field in CORE_METRICS:
                if not np.isclose(check[field], previous[field], rtol=0, atol=1e-12):
                    raise ValueError(f"Saved {model} original-to-{test_audio} {field} disagrees with its predictions")
            yield dict(model=model, train_audio="original", test_audio=test_audio,
                       **{field: check[field] for field in CORE_METRICS})


def fit_and_measure(model, matched, original, rows, splits, cfg, device, ast_path, out):
    train, valid, test = splits
    started = perf_counter()
    estimator, threshold, history, details = fit(model, matched, rows, train, valid, cfg, device, ast_path)
    training_seconds = perf_counter() - started

    # Save the exact validation score path used to select the threshold.
    if model in {"cnn", "tuned_ast"}:
        array = matched["mel" if model == "cnn" else "ast_input"]
        valid_score = raw_predict(estimator, array[valid], device, details["batch_size"])
    else:
        array = matched["mfcc" if model == "mfcc" else "embedding"]
        valid_score = estimator.predict_proba(array[valid])[:, 1]
    validation = aggregate(rows.iloc[valid].assign(score=valid_score))
    if threshold_for(validation) != threshold:
        raise ValueError(f"{model}: selected checkpoint did not reproduce its matched validation threshold")

    checkpoint = save_model(model, estimator, out / "checkpoints")
    write_json(out / "checkpoints" / f"{model}.json", dict(
        model=model, threshold=threshold, checkpoint=checkpoint, config=cfg, train_audio="matched",
        threshold_data="matched validation only", ast_revision=AST_REV if "ast" in model else None,
        training_seconds=training_seconds, **details))
    if history:
        write_csv(out / "training" / f"{model}_history.csv", history)
    else:
        write_json(out / "training" / f"{model}_selection.json",
                   dict(candidate_c=[.01, .1, 1., 10.], training_seconds=training_seconds, **details))
    write_csv(out / "predictions" / f"{model}_matched_validation.csv",
              validation.assign(threshold=threshold, prediction=(validation.score >= threshold).astype(int)))

    output = []
    for tag, cache in (("matched", matched), ("original", original)):
        _, tracks, elapsed = scored(model, estimator, cache, rows, test, device, cfg)
        report = metrics(tracks, threshold)
        write_csv(out / "predictions" / f"{model}_test_{tag}.csv",
                  tracks.assign(threshold=threshold, prediction=(tracks.score >= threshold).astype(int)))
        write_csv(out / "metrics" / f"{model}_slices_{tag}.csv", by_group(tracks, threshold))
        metrics_row = {field: report[field] for field in CORE_METRICS}
        output.append(dict(model=model, train_audio="matched", test_audio=tag, **metrics_row))
        print(f"{model} matched->{tag}: threshold={threshold:.9g}, AUC={report['roc_auc']:.6f}, "
              f"F1={report['f1']:.6f}, FPR={report['false_positive_rate']:.6f}, "
              f"inference={elapsed:.2f}s", flush=True)
    del estimator
    torch.cuda.empty_cache()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/research/manifest.csv"))
    parser.add_argument("--saved", type=Path, default=Path("results/pilot"))
    parser.add_argument("--sensitivity", type=Path, default=Path("results/codec_sensitivity_pilot"))
    parser.add_argument("--ast-path", type=Path, default=Path("data/pretrained/ast"))
    parser.add_argument("--original-cache", type=Path, default=Path("data/features"))
    parser.add_argument("--matched-cache", type=Path, default=Path("data/features_codec_matched_pilot"))
    parser.add_argument("--out", type=Path, default=Path("results/codec_matched_training_pilot"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    models = tuple(dict.fromkeys(args.models))

    if args.out.exists() or args.matched_cache.exists():
        raise FileExistsError("The output and matched feature cache must be new directories")
    if not (args.ast_path / "model.safetensors").is_file():
        raise FileNotFoundError("The original pinned local AST base is required")
    device = device_for("auto")
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected the original CUDA bfloat16 inference and training profile")
    cfg = read_json(args.saved / "run.json")["config"]
    previous = read_json(args.sensitivity / "protocol.json")
    digest = file_digest(args.manifest)
    if (cfg["clips_per_track"], cfg["segment_seconds"]) != (1, 10) or digest != previous["manifest_sha256"]:
        raise ValueError("The original single 10-second window Pilot manifest is required")
    treatment_script = Path(__file__).with_name("evaluate_codec_sensitivity.py")
    version = subprocess.check_output([FFMPEG, "-version"], text=True).splitlines()[0]
    if file_digest(treatment_script) != previous["script_sha256"] or version != previous["ffmpeg"]:
        raise ValueError("The preprocessing implementation or FFmpeg differs from the previous experiment")
    if previous["pretrained"]["revision"] != AST_REV:
        raise ValueError("Unexpected AST revision")

    frame = read_manifest(args.manifest)
    original = original_features(frame, args.original_cache, cfg, device)
    rows = original["index"].merge(frame, on=["track_id", "sample_id"], how="left", validate="one_to_one")
    splits = tuple(indices(rows, name) for name in ("train", "validation", "test"))
    if tuple(map(len, splits)) != (621, 208, 207):
        raise ValueError("Unexpected Pilot split sizes")
    verify_disjoint(rows, *splits)
    reused = list(prior_rows(args.saved, args.sensitivity, rows.iloc[splits[2]], models))

    args.out.mkdir(parents=True)
    run = environment(args.manifest, cfg, device)
    run.update(status="running", models_requested=models, models_completed=[], train_audio="matched",
               split_counts={name: {"human": int(group.label.eq(0).sum()), "ai": int(group.label.eq(1).sum())}
                             for name, group in rows.groupby("split")},
               source_run_git_commit=previous["clean_run_git_commit"], treatment=TREATMENT,
               treatment_script_sha256=file_digest(treatment_script), ffmpeg=version,
               retraining_script_sha256=file_digest(Path(__file__)),
               original_test_cache_key=original["folder"].name,
               pretrained_weight_sha256=file_digest(args.ast_path / "model.safetensors"),
               threshold_rule="Max matched-validation track F1; ties go to the highest threshold")
    write_json(args.out / "run.json", run)
    write_csv(args.out / "reused_metrics.csv", reused)
    initialize(cfg["seed"])
    clock = perf_counter()
    matched = matched_features(rows, cfg, args.matched_cache, args.out)
    measured = []
    for model in models:
        if "ast" in model and "ast_input" not in matched:
            cached_embeddings(matched, args.ast_path, device, cfg)
        measured.extend(fit_and_measure(model, matched, original, rows, splits, cfg, device, args.ast_path, args.out))
        write_csv(args.out / "new_metrics.csv", measured)
        write_csv(args.out / "four_way_comparison.csv", reused + measured)
        run["models_completed"].append(model)
        write_json(args.out / "run.json", run)
    run.update(status="complete", elapsed_seconds=round(perf_counter() - clock, 2))
    write_json(args.out / "run.json", run)


if __name__ == "__main__":
    main()
