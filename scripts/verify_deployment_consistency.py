"""Compare the live Gradio workspace to archived Pilot predictions without fitting."""

import argparse
from hashlib import file_digest
from html import unescape
import json
from pathlib import Path
import re
import tempfile

from gradio_client import Client, handle_file
import numpy as np
import pandas as pd

from evaluate_codec_sensitivity import matched_transform
from music_detector.audio import load_audio, make_segments
from music_detector.matched_audio import matched_windows

MODELS = ("mfcc", "cnn", "frozen_ast", "tuned_ast")
MATCHED = Path("results/codec_matched_training_pilot")
PILOT = Path("results/pilot")
SCORE_TOLERANCE = 1e-5


def csv_table(path, key):
    return pd.read_csv(path, float_precision="round_trip").set_index(key, verify_integrity=True)


def read_attr(markup, name):
    match = re.search(fr'\bdata-{name}="([^"]*)"', markup)
    if not match:
        raise ValueError(f"Response lacks data-{name}.")
    return unescape(match.group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file for this verification.")

    manifest = csv_table("data/research/manifest.csv", "track_id")
    test = manifest.loc[manifest.split.eq("test")].copy()
    test["stratum"] = test.generator.where(test.dataset_source.ne("FakeMusicCaps"), "FakeMusicCaps")
    panel = (test.sort_values(["duration", "sample_id"])
             .groupby("stratum", sort=True, group_keys=False).head(2))
    reference = csv_table(PILOT / "predictions/cnn_clips.csv", "track_id")
    offline = {
        "original": {model: csv_table(PILOT / f"predictions/{model}_tracks.csv", "track_id") for model in MODELS},
        "matched": {model: csv_table(MATCHED / f"predictions/{model}_test_matched.csv", "track_id") for model in MODELS},
    }
    thresholds = {
        version: {
            model: json.loads((folder / f"checkpoints/{model}.json").read_text(encoding="utf-8"))["threshold"]
            for model in MODELS
        }
        for version, folder in (("original", PILOT), ("matched", MATCHED))
    }
    metrics = pd.read_csv(MATCHED / "four_way_comparison.csv", float_precision="round_trip")
    for (version, model), pair in metrics.groupby(["train_audio", "model"]):
        if len(pair) != 2 or not pair.threshold.eq(thresholds[version][model]).all():
            raise ValueError(f"Offline threshold disagreement for {version}/{model}.")

    client = Client(args.url, download_files=False, verbose=False)
    config = client.config
    defaults = {item["props"].get("elem_id"): item["props"].get("value") for item in config["components"]}
    if (defaults["training-select"], defaults["model-select"]) != ("matched", "frozen_ast"):
        raise ValueError("Gradio is missing the expected default training version and model.")
    comparisons = []
    for track_id, row in panel.iterrows():
        path = Path(row.file_path)
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != row.checksum:
                raise ValueError(f"Source audio bytes differ for {track_id}.")
        # This is the window and treatment used by the independently archived retraining script.
        wave, rate = load_audio(path)
        [(offset, window)] = make_segments(wave, rate, 10, 1)
        with tempfile.TemporaryDirectory() as scratch:
            expected = matched_transform(window, Path(scratch) / "reference.mp3")
            [actual] = matched_windows([window])
            if expected.tobytes() != actual.tobytes():
                raise ValueError(f"Codec treatment differs at sample level for {track_id}.")

        for version in ("original", "matched"):
            summary, mel, timeline, status, *_ = client.predict(
                handle_file(str(path.resolve())), "frozen_ast", True, version, api_name="/analyze_track"
            )
            if "Analysis complete." not in status or read_attr(summary, "training") != version:
                raise ValueError(f"Unexpected response for {version}/{track_id}: {status}")
            if "data:image/png;base64," not in mel:
                raise ValueError("Response lacks a spectrogram.")
            records = {r["id"]: r for r in json.loads(read_attr(summary, "records"))}
            chart = json.loads(read_attr(timeline, "chart"))
            series = {r["id"]: r for r in chart["series"]}
            [index] = [i for i, values in enumerate(chart["windows"]) if values[2]]
            start, end, _ = chart["windows"][index]
            saved_window = reference.loc[track_id]
            np.testing.assert_allclose([start, end - start],
                                       [saved_window.offset_seconds, saved_window.content_seconds],
                                       rtol=0, atol=1e-9)
            for model in MODELS:
                record, line = records[model], series[model]
                saved = offline[version][model].loc[track_id]
                expected_score = float(np.float32(saved.score)) if model in ("cnn", "tuned_ast") else float(saved.score)
                threshold = thresholds[version][model]
                if version == "matched" and saved.threshold != threshold:
                    raise ValueError(f"Unmatched validation threshold in saved predictions for {model}.")
                if record["threshold"] != threshold or line["threshold"] != threshold:
                    raise ValueError(f"Unmatched validation threshold from Gradio for {model}.")
                expected_label = "AI-generated" if expected_score >= threshold else "Human"
                actual_score = record["score"]
                if line["scores"][index] != actual_score:
                    raise ValueError(f"Track score differs from its reference window for {track_id}/{model}.")
                comparisons.append({
                    "track_id": track_id, "stratum": row.stratum, "training": version, "model": model,
                    "start_seconds": start, "end_seconds": end, "threshold": threshold,
                    "offline_score": expected_score, "web_score": actual_score,
                    "absolute_difference": abs(expected_score - actual_score),
                    "offline_classification": expected_label, "web_classification": record["classification"],
                })
            print(f"{version:8} {track_id}: "
                  f"max abs difference {max(r['absolute_difference'] for r in comparisons[-len(MODELS):]):.9g}",
                  flush=True)

    results = {
        "gradio": config["version"], "training_default": "matched", "model_default": "frozen_ast",
        "held_out_tracks": len(panel), "byte_identical_codec_windows": len(panel),
        "tolerance": SCORE_TOLERANCE, "comparisons": comparisons,
    }
    results["max_absolute_difference"] = max(row["absolute_difference"] for row in comparisons)
    results["classifications_agree"] = sum(row["offline_classification"] == row["web_classification"]
                                          for row in comparisons)
    results["scores_within_tolerance"] = sum(row["absolute_difference"] <= SCORE_TOLERANCE for row in comparisons)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(results, indent=2) + "\n")
    if min(results["classifications_agree"], results["scores_within_tolerance"]) != len(comparisons):
        raise SystemExit("Differences exceed the verification criterion. Inspect the saved comparisons.")


if __name__ == "__main__":
    main()
