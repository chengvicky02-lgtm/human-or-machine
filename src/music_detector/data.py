"""Track inventory, duplicate grouping and immutable evaluation splits."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import StratifiedGroupKFold

SPLITS = ("train", "validation", "test")
REQUIRED = {"sample_id", "track_id", "source_group_id", "file_path", "label",
            "generator", "dataset_source"}
IDENTITY = ("track_id", "source_group_id", "checksum", "pcm_checksum", "group_id")


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe(row):
    path = Path(row["file_path"])
    try:
        digest = file_digest(path)
        with sf.SoundFile(path) as f:
            pcm = hashlib.sha256()
            peak = 0.
            for block in f.blocks(blocksize=65536, dtype="float32", always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError("Non-finite decoded PCM")
                peak = max(peak, float(np.max(np.abs(block))))
                pcm.update(block.astype("<f4", copy=False).tobytes())
            if f.frames < f.samplerate or peak <= 1e-7:
                raise ValueError("Audio is shorter than 1 second or digitally silent")
            pcm.update(f"{f.samplerate}:{f.channels}".encode())
            return dict(row, original_sample_rate=f.samplerate, duration=f.frames / f.samplerate,
                        audio_format=f.format, original_channels=f.channels, checksum=digest,
                        pcm_checksum=pcm.hexdigest(),
                        container_bitrate=8 * path.stat().st_size * f.samplerate / f.frames), None
    except (OSError, RuntimeError, ValueError) as exc:
        return None, {"sample_id": row["sample_id"], "error": str(exc)}


def connected_groups(frame):
    parents = list(range(len(frame)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for key in IDENTITY[:-1]:
        ids = {}
        for i, value in enumerate(frame[key]):
            if value in ids:
                parents[find(i)] = find(ids[value])
            else:
                ids[value] = i
        if key in {"track_id", "checksum", "pcm_checksum"}:
            contradictory = frame.groupby(key)["label"].nunique().gt(1)
            if contradictory.any():
                raise ValueError(f"Conflicting labeled copies for {key}: {contradictory.sum()}")
    return [frame.iloc[find(i)]["sample_id"] for i in range(len(frame))]


def make_splits(frame, seed):
    data = frame.sort_values("sample_id").reset_index(drop=True).copy()
    data["group_id"] = connected_groups(data)
    before = len(data)
    data = data.drop_duplicates("checksum").drop_duplicates("pcm_checksum").reset_index(drop=True)
    print(f"Removed {before - len(data)} exact byte/decoded PCM duplicates.", flush=True)

    generator_counts = data.groupby("generator")["group_id"].nunique()
    if (generator_counts < 5).any():
        raise ValueError(f"Need at least five groups per generator: {generator_counts.to_dict()}")
    if data["label"].nunique() != 2:
        raise ValueError("Both classes are required")
    # Choose a pair of disjoint folds using class/generator counts only.
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed)
                 .split(data, data["generator"], groups=data["group_id"]))
    totals = data["generator"].value_counts()
    def penalty(index):
        counts = data.iloc[index]["generator"].value_counts().reindex(totals.index, fill_value=0)
        return ((counts / totals - .20).abs()).sum() + 3 * counts.eq(0).sum()
    best = None
    for i, (_, valid) in enumerate(folds):
        for j, (_, test) in enumerate(folds):
            if i == j:
                continue
            train = np.setdiff1d(np.arange(len(data)), np.r_[valid, test])
            if data.iloc[train]["generator"].nunique() != len(totals):
                continue
            if min(data.iloc[valid]["generator"].nunique(), data.iloc[test]["generator"].nunique()) != len(totals):
                continue
            rank = (penalty(valid) + penalty(test), i, j)
            if best is None or rank < best[0]:
                best = (rank, valid, test)
    if best is None:
        raise ValueError("No group-disjoint fold pair covers every generator")
    _, valid, test = best
    data["split"] = "train"
    data.loc[valid, "split"] = "validation"
    data.loc[test, "split"] = "test"
    validate(data)
    return data


def validate(df):
    for key in IDENTITY:
        if df[key].isna().any() or df[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing identity field {key}")
        cross = df.groupby(key)["split"].nunique().gt(1)
        if cross.any():
            raise ValueError(f"Data leakage: {int(cross.sum())} {key} values cross splits")
    if not df["sample_id"].is_unique or not df["track_id"].is_unique:
        raise ValueError("sample_id and track_id must each be unique after deduplication")
    if set(df["split"]) != set(SPLITS):
        raise ValueError("All three splits are required")
    for name, subset in df.groupby("split"):
        if set(subset["label"]) != {0, 1}:
            raise ValueError(f"Split {name} must contain both classes")
        if set(subset["generator"]) != set(df["generator"]):
            raise ValueError(f"Split {name} must contain each generator")


def prepare(inventory, out, seed, workers):
    source = pd.read_csv(inventory, keep_default_na=False)
    if REQUIRED - set(source):
        raise ValueError(f"Inventory missing fields: {sorted(REQUIRED - set(source))}")
    if not source["sample_id"].is_unique or not source["track_id"].is_unique:
        raise ValueError("Each inventory row must identify one unique original track")
    if not set(source["label"]) <= {0, 1}:
        raise ValueError("Labels must be integers 0=human, 1=AI")
    if not (source["generator"].eq("human") == source["label"].eq(0)).all():
        raise ValueError("Human label and generator disagree")
    if source[list(REQUIRED - {"label"})].astype(str).apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("A required inventory value is empty")
    with ThreadPoolExecutor(workers) as pool:
        checked = list(pool.map(probe, source.to_dict("records")))
    rows = [row for row, _ in checked if row is not None]
    failures = [error for _, error in checked if error is not None]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name("decode_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    lost = Counter(source["generator"]) - Counter(row["generator"] for row in rows)
    print(f"Unusable files by generator: {dict(lost)}", flush=True)
    data = make_splits(pd.DataFrame(rows), seed)
    temp = out.with_suffix(".part")
    data.to_csv(temp, index=False)
    temp.replace(out)
    summary = (data.groupby(["split", "dataset_source", "label", "generator"])
               .agg(tracks=("track_id", "size"), duration_min=("duration", "min"),
                    duration_median=("duration", "median"), duration_max=("duration", "max"))
               .reset_index())
    summary.to_csv(out.with_name("dataset_summary.csv"), index=False)
    print(summary.to_string(index=False), flush=True)
    return data


def read_manifest(path):
    data = pd.read_csv(path, keep_default_na=False)
    validate(data)
    return data
