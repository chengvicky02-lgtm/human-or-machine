"""Recompute the reported results from local prediction tables without audio or weights."""
import json
from itertools import product
from pathlib import Path

import pandas as pd
import pytest

from music_detector.metrics import metrics, threshold_for


RESULTS = Path(__file__).resolve().parents[1] / "results"
PILOT = RESULTS / "pilot"
MATCHED = RESULTS / "codec_matched_training_pilot"
EXPANDED = RESULTS / "standard"
MODELS = ("mfcc", "cnn", "frozen_ast", "tuned_ast")
RUNS = {"original": PILOT, "matched": MATCHED}


def table(path):
    return pd.read_csv(path, float_precision="round_trip")


def scores(model, training, condition):
    if training == "original" and condition == "matched":
        pairs = table(RESULTS / "codec_sensitivity_pilot" / f"{model}_paired_tracks.csv")
        frame = pairs.rename(columns={"matched_score": "score"})
    else:
        suffix = {
            "original": {"original": "tracks", "validation": "validation"},
            "matched": {"original": "test_original", "matched": "test_matched",
                        "validation": "matched_validation"},
        }[training][condition]
        frame = table(RUNS[training] / "predictions" / f"{model}_{suffix}.csv")
    # Neural scores were serialized from float32, including exact threshold ties.
    if model in ("cnn", "tuned_ast"):
        frame["score"] = frame.score.astype("float32")
    return frame.set_index("track_id", verify_integrity=True)


def check_metrics(frame, row):
    calculated = metrics(frame, row.threshold)
    for key in ("n", "tn", "fp", "fn", "tp", "accuracy", "precision", "recall",
                "false_positive_rate", "roc_auc", "f1"):
        assert calculated[key] == pytest.approx(row[key], abs=1e-12), key


def test_four_way_scores_and_validation_thresholds():
    summary = table(MATCHED / "four_way_comparison.csv").set_index(
        ["model", "train_audio", "test_audio"], verify_integrity=True)
    assert set(summary.index) == set(product(MODELS, RUNS, RUNS))
    pilot = table(PILOT / "dataset.csv").set_index("track_id", verify_integrity=True)
    for model, training in product(MODELS, RUNS):
        valid = scores(model, training, "validation")
        assert valid.label.to_dict() == pilot[pilot.split == "validation"].label.to_dict()
        threshold = threshold_for(valid)
        for condition in RUNS:
            row = summary.loc[model, training, condition]
            test = scores(model, training, condition)
            assert test.label.to_dict() == pilot[pilot.split == "test"].label.to_dict()
            assert row.threshold == threshold
            check_metrics(test, row)


def test_expanded_frozen_ast_transfer():
    summary = table(EXPANDED / "metrics/cross_generator.csv")
    held_out = summary[(summary.model == "frozen_ast") & summary.held_out].set_index(
        ["scenario", "test_generator"], verify_integrity=True)
    test = table(EXPANDED / "dataset.csv").query("split == 'test'")
    for source, target in (("suno", "udio"), ("udio", "suno")):
        row = held_out.loc[source, target]
        frame = table(EXPANDED / f"predictions/cross/frozen_ast_{source}_{target}.csv")
        expected = test[test.generator.isin(["human", target])]
        assert frame.track_id.is_unique and set(frame.track_id) == set(expected.track_id)
        check_metrics(frame, row)


def test_cnn_crop_preserves_ranking_below_the_clean_threshold():
    summary = table(PILOT / "metrics/robustness.csv").query("model == 'cnn'").set_index(
        ["condition", "level"], verify_integrity=True)
    threshold = threshold_for(scores("cnn", "original", "validation"))
    for condition, level in (("clean", 0), ("duration", 1)):
        row = summary.loc[condition, level]
        frame = table(PILOT / f"predictions/robustness/cnn_{condition}_{level}.csv")
        assert row.threshold == threshold
        check_metrics(frame, row)
        assert frame[frame.label == 0].score.max() < frame[frame.label == 1].score.min()
        assert row.f1 == (1 if condition == "clean" else 0)
        if condition == "duration":
            assert frame.score.max() < threshold


def test_recorded_gradio_parity():
    report = json.loads((RESULTS / "deployment_verification/gradio_parity.json").read_text("utf-8"))
    records = pd.DataFrame(report["comparisons"])
    ids = set(records.track_id)
    assert len(ids) == report["held_out_tracks"] == report["byte_identical_codec_windows"] == 8
    assert len(records) == len(ids) * len(MODELS) * len(RUNS)
    assert len(records) == report["classifications_agree"] == report["scores_within_tolerance"]
    assert records.absolute_difference.max() == report["max_absolute_difference"]
    for model, training in product(MODELS, RUNS):
        panel = records[(records.model == model) & (records.training == training)]
        assert set(panel.track_id) == ids and panel.track_id.is_unique
        offline = scores(model, training, training)
        threshold = threshold_for(scores(model, training, "validation"))
        for row in panel.itertuples():
            assert row.threshold == threshold
            assert row.offline_score == offline.at[row.track_id, "score"]
            assert abs(row.web_score - row.offline_score) == row.absolute_difference <= report["tolerance"]
            assert row.web_classification == row.offline_classification
            for score in (row.web_score, row.offline_score):
                assert row.web_classification == ("AI-generated" if score >= threshold else "Human")
