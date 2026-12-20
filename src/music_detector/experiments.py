"""Run and record fixed-protocol comparisons."""
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .audio import build_features, stable_rng
from .data import file_digest, read_manifest
from .metrics import aggregate, by_group, confidence_interval, metrics
from .models import (AST_ID, AST_REV, cached_embeddings, device_for, fit, initialize,
                     input_ast, join_labels, load_model, predict, save_model)

CORE_PERTURBATIONS = [("mp3", x) for x in (320, 128, 64)] + [
    ("noise", x) for x in (30, 20, 10, 5)
] + [("duration", x) for x in (1, 3, 5, 10)]
EXTRA_PERTURBATIONS = [("stretch", x) for x in (.8, .9, 1., 1.1, 1.2)] + [
    ("pitch", x) for x in (-2, -1, 0, 1, 2)
]


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    pd.DataFrame(values).to_csv(tmp, index=False)
    tmp.replace(path)


def indices(rows, split, generators=None):
    mask = rows["split"].eq(split)
    if generators is not None:
        mask &= rows.generator.isin(["human", *generators])
    return np.flatnonzero(mask)


def verify_disjoint(rows, train, valid, test, held_out=None):
    subsets = [rows.iloc[idx] for idx in (train, valid, test)]
    for field in ("track_id", "group_id", "source_group_id", "checksum", "pcm_checksum"):
        a, b, c = [set(subset[field]) for subset in subsets]
        if a & b or a & c or b & c:
            raise ValueError(f"Leakage in {field}")
    if held_out and any(held_out in set(s.generator) for s in subsets[:2]):
        raise ValueError(f"Held-out generator {held_out} leaked into fit or validation")


def scored(model, estimator, cache, rows, idx, device, cfg):
    start = perf_counter()
    scores = predict(model, estimator, cache, rows, idx, device, cfg)
    elapsed = perf_counter() - start
    fields = ["sample_id", "clip_id", "track_id", "offset_seconds", "content_seconds", "label",
              "generator", "dataset_source", "group_id", "split"]
    clips = rows.iloc[idx][fields].assign(score=scores)
    return clips, aggregate(clips), elapsed


def configure_cache(cache, models, ast_path, device, cfg):
    if "frozen_ast" in models:
        cached_embeddings(cache, ast_path, device, cfg)
    if "tuned_ast" in models and "ast_input" not in cache:
        input_ast(cache, ast_path, cfg["workers"])


def environment(manifest, config, device):
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    return dict(config=config, manifest_sha256=file_digest(manifest),
                python=platform.python_version(), platform=platform.platform(),
                device=str(device), device_name=torch.cuda.get_device_name(device)
                if device.type == "cuda" else platform.processor(),
                cuda_version=torch.version.cuda, git_commit=revision.stdout.strip(),
                git_dirty=bool(status.stdout.strip()),
                pretrained={"id": AST_ID, "revision": AST_REV},
                versions={name: version(name) for name in
                          ["torch", "transformers", "librosa", "numpy", "pandas",
                           "scikit-learn", "soundfile"]})


def build_clean(frame, cache_path, cfg, models, ast_path, device):
    need_ast = bool({"frozen_ast", "tuned_ast"} & set(models))
    cache = build_features(frame, cache_path, cfg, need_ast=need_ast)
    configure_cache(cache, models, ast_path, device, cfg)
    return cache, join_labels(cache, frame)


def check_run_profile(manifest, out, cfg):
    run_path = out / "run.json"
    if run_path.exists():
        record = json.loads(run_path.read_text(encoding="utf-8"))
        if record["manifest_sha256"] != file_digest(manifest) or record["config"] != cfg:
            raise ValueError("Output folder belongs to a different manifest or profile. Use a new --out folder.")


def train_suite(manifest, out, cfg, models, device, ast_path, cache_path):
    frame = read_manifest(manifest)
    initialize(cfg["seed"])
    device = device_for(device)
    out.mkdir(parents=True, exist_ok=True)
    run = environment(manifest, cfg, device)
    check_run_profile(manifest, out, cfg)
    write_json(out / "run.json", run)
    write_csv(out / "dataset.csv", frame.drop(columns=["archive", "member", "file_path"], errors="ignore"))
    cache = build_features(frame, cache_path, cfg, need_ast=bool({"frozen_ast", "tuned_ast"} & set(models)))
    rows = join_labels(cache, frame)
    train, valid, test = (indices(rows, split) for split in ("train", "validation", "test"))
    verify_disjoint(rows, train, valid, test)
    summary = {}
    if (out / "metrics" / "performance.csv").exists():
        for file in (out / "metrics").glob("*.json"):
            record = json.loads(file.read_text())
            if "track" in record:
                summary[record["track"]["model"]] = record["track"]
    for model in models:
        configure_cache(cache, [model], ast_path, device, cfg)
        started = perf_counter()
        estimator, threshold, history, details = fit(model, cache, rows, train, valid, cfg, device, ast_path)
        fitting = perf_counter() - started
        name = save_model(model, estimator, out / "checkpoints")
        write_json(out / "checkpoints" / f"{model}.json", dict(
            model=model, threshold=threshold, checkpoint=name, config=cfg,
            ast_revision=AST_REV if "ast" in model else None, training_seconds=fitting, **details))
        clips, tracks, elapsed = scored(model, estimator, cache, rows, test, device, cfg)
        _, valid_tracks, _ = scored(model, estimator, cache, rows, valid, device, cfg)
        write_csv(out / "predictions" / f"{model}_tracks.csv", tracks)
        write_csv(out / "predictions" / f"{model}_clips.csv", clips)
        write_csv(out / "predictions" / f"{model}_validation.csv", valid_tracks)
        if history:
            write_csv(out / "metrics" / f"{model}_history.csv", history)
        write_csv(out / "metrics" / f"{model}_slices.csv", by_group(tracks, threshold))
        record = dict(model=model, training_seconds=fitting, inference_seconds=elapsed,
                      inference_ms_per_clip=1000 * elapsed / len(clips),
                      trainable_parameters=details["trainable_parameters"],
                      **metrics(tracks, threshold), **confidence_interval(tracks, cfg["bootstrap"], cfg["seed"]))
        write_json(out / "metrics" / f"{model}.json", {"track": record, "clip": metrics(clips, threshold)})
        summary[model] = record
        write_csv(out / "metrics" / "performance.csv", list(summary.values()))
        print(f"{model}: track AUC={record['roc_auc']:.4f}, F1={record['f1']:.4f}, "
              f"fit {fitting:.1f}s", flush=True)
        del estimator
        if device.type == "cuda":
            torch.cuda.empty_cache()


def stratified_clip_budget(rows, available, budget, seed, key):
    tracks = rows.iloc[available].drop_duplicates("track_id")
    if not len(tracks):
        return np.asarray([], dtype=np.int64)
    rng = stable_rng(seed, key)
    picked = rng.choice(tracks.track_id, min(len(tracks), budget), replace=False)
    return available[rows.iloc[available].track_id.isin(picked).to_numpy()]


def cross_suite(manifest, out, cfg, models, device, ast_path, cache_path):
    check_run_profile(manifest, out, cfg)
    frame = read_manifest(manifest)
    initialize(cfg["seed"])
    device = device_for(device)
    cache, rows = build_clean(frame, cache_path, cfg, models, ast_path, device)
    generators = sorted(set(frame.generator) - {"human"})
    scenarios = []
    if {"suno", "udio"} <= set(generators):
        scenarios.extend([("suno", ["suno"], ["suno", "udio"], None),
                          ("udio", ["udio"], ["udio", "suno"], None)])
    caps = sorted(frame.loc[frame.dataset_source.eq("FakeMusicCaps"), "generator"].unique())
    for g in caps:
        seen = [available for available in caps if available != g]
        if seen:
            scenarios.append((f"caps_without_{g}", seen, [g, *seen], None))
    if caps and {"suno", "udio"} <= set(generators):
        counts = [frame[frame.split.eq("train") & frame.generator.eq(g)].track_id.nunique() for g in ("suno", "udio")]
        budget = (min(counts) // 2) * 2
        if budget >= 4:
            scenarios.extend([("budget_suno", ["suno"], caps, budget),
                              ("budget_udio", ["udio"], caps, budget),
                              ("budget_suno_udio", ["suno", "udio"], caps, budget)])
    if not scenarios:
        raise ValueError("No supported generator holdout combinations in this manifest")
    results = []
    for name, seen, testing, budget in scenarios:
        masks = [indices(rows, "train", seen), indices(rows, "validation", seen)]
        if budget:
            masks = []
            for split in ("train", "validation"):
                split_budget = budget if split == "train" else 2 * min(
                    frame[frame.split.eq("validation") & frame.generator.eq(g)].track_id.nunique() // 2
                    for g in ("suno", "udio"))
                parts = []
                for g in ["human", *seen]:
                    pool = np.flatnonzero(rows.split.eq(split) & rows.generator.eq(g))
                    parts.append(stratified_clip_budget(rows, pool, split_budget if g == "human"
                                                       else split_budget // len(seen), cfg["seed"], (split, g)))
                masks.append(np.sort(np.concatenate(parts)))
        train, valid = masks
        for model in models:
            estimator, threshold, _, _ = fit(model, cache, rows, train, valid, cfg, device, ast_path)
            current = []
            for g in testing:
                test = indices(rows, "test", [g])
                verify_disjoint(rows, train, valid, test, g if g not in seen else None)
                _, tracks, _ = scored(model, estimator, cache, rows, test, device, cfg)
                write_csv(out / "predictions" / "cross" / f"{model}_{name}_{g}.csv", tracks)
                current.append(dict(model=model, train_generators="+".join(seen), scenario=name,
                                    test_generator=g, held_out=g not in seen,
                                    train_positive_tracks=int(rows.iloc[train].query("label == 1").track_id.nunique()),
                                    train_human_tracks=int(rows.iloc[train].query("label == 0").track_id.nunique()),
                                    **metrics(tracks, threshold)))
            comparison = [entry["roc_auc"] for entry in current if not entry["held_out"]]
            for entry in current:
                entry["auc_gap_from_seen_mean"] = (
                    float(np.mean(comparison) - entry["roc_auc"]) if comparison and entry["held_out"] else None)
            results.extend(current)
            write_csv(out / "metrics" / "cross_generator.csv", results)
            print(f"{name} {model}: " + ", ".join(f"{v['test_generator']} AUC={v['roc_auc']:.3f}" for v in current), flush=True)
            del estimator


def robustness_suite(manifest, out, cfg, models, device, ast_path, cache_path, full):
    check_run_profile(manifest, out, cfg)
    frame = read_manifest(manifest)
    initialize(cfg["seed"])
    device = device_for(device)
    frame = frame[frame.split.eq("test")].reset_index(drop=True)
    bundles = {}
    for model in models:
        checkpoint = out / "checkpoints"
        threshold = json.loads((checkpoint / f"{model}.json").read_text())["threshold"]
        bundles[model] = load_model(model, checkpoint, device, ast_path), threshold
    conditions = [("clean", 0), *CORE_PERTURBATIONS]
    if full:
        conditions.extend(EXTRA_PERTURBATIONS)
    results, baselines = [], {}
    need_ast = bool({"frozen_ast", "tuned_ast"} & set(models))
    for kind, level in conditions:
        cache = build_features(frame, cache_path, cfg, (kind, level), need_ast=need_ast)
        configure_cache(cache, models, ast_path, device, cfg)
        rows = join_labels(cache, frame)
        for model, (estimator, threshold) in bundles.items():
            _, tracks, elapsed = scored(model, estimator, cache, rows, np.arange(len(rows)), device, cfg)
            record = dict(model=model, condition=kind, level=level, inference_seconds=elapsed,
                          **metrics(tracks, threshold))
            if kind == "clean":
                baselines[model] = record.copy()
            for metric in ("roc_auc", "f1", "accuracy"):
                clean = baselines[model][metric]
                drop = clean - record[metric]
                record[f"{metric}_drop"] = drop
                record[f"{metric}_relative_drop"] = drop / clean if clean else None
            results.append(record)
            write_csv(out / "predictions" / "robustness" / f"{model}_{kind}_{level}.csv", tracks)
        write_csv(out / "metrics" / "robustness.csv", results)


def augmentation_suite(manifest, out, cfg, device, cache_path):
    check_run_profile(manifest, out, cfg)
    cfg = dict(cfg, patience=max(cfg["epochs"], cfg["patience"]))
    initialize(cfg["seed"])
    device = device_for(device)
    frame = read_manifest(manifest)
    model = "cnn"
    cache, rows = build_clean(frame, cache_path, cfg, [model], None, device)
    train_frame = frame[frame.split.eq("train")]
    modified = build_features(train_frame, cache_path, cfg, training_augment=True)
    location = pd.Series(np.arange(len(modified["index"])), index=modified["index"].clip_id)
    train_idx = indices(rows, "train")
    changed = np.array(cache["mel"])
    changed[train_idx] = modified["mel"][location.loc[rows.iloc[train_idx].clip_id].to_numpy()]
    scenarios = [("all_generators", None, None)]
    if {"suno", "udio"} <= set(frame.generator):
        scenarios.append(("suno_holdout_udio", ["suno"], ["udio"]))
    records = []
    for name, seen, testing in scenarios:
        train, valid = indices(rows, "train", seen), indices(rows, "validation", seen)
        test = indices(rows, "test", testing)
        verify_disjoint(rows, train, valid, test, "udio" if testing else None)
        for aug in (False, True):
            estimator, threshold, history, _ = fit(
                model, cache, rows, train, valid, cfg, device, None, changed if aug else None)
            write_csv(out / "metrics" / f"augmentation_{name}_{aug}_history.csv", history)
            save_model(model, estimator, out / "checkpoints" / f"augmentation_{name}_{aug}")
            write_json(out / "checkpoints" / f"augmentation_{name}_{aug}" / "cnn.json",
                       dict(model=model, threshold=threshold, checkpoint="cnn.pt", config=cfg))
            for setting in (("clean", 0), ("mp3", 64), ("noise", 10)):
                subset = frame[frame.track_id.isin(rows.iloc[test].track_id)]
                tested = build_features(subset, cache_path, cfg, setting)
                tested_rows = join_labels(tested, subset)
                _, tracks, _ = scored(model, estimator, tested, tested_rows, np.arange(len(tested_rows)), device, cfg)
                write_csv(out / "predictions" / "augmentation" /
                          f"{name}_{aug}_{setting[0]}_{setting[1]}.csv", tracks)
                records.append(dict(scenario=name, augmented=aug, condition=setting[0],
                                    level=setting[1], **metrics(tracks, threshold)))
            write_csv(out / "metrics" / "augmentation.csv", records)
