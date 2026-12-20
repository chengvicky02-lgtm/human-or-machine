import numpy as np
import pandas as pd
import pytest

from music_detector.audio import perturb, segment_starts
from music_detector.data import make_splits, validate
from music_detector.metrics import aggregate, metrics, threshold_for


def records():
    rows = []
    for gen in ("human", "suno", "udio"):
        for i in range(25):
            token = f"{gen}-{i}"
            group = f"shared-prompt-{i}" if gen != "human" else token
            rows.append(dict(sample_id=token, track_id=token, source_group_id=group,
                             checksum=token, pcm_checksum=token, generator=gen,
                             label=int(gen != "human")))
    return pd.DataFrame(rows)


def test_prompt_groups_are_partitioned_before_clip_expansion():
    tracks = make_splits(records(), 42)
    assert len(tracks) == 75
    assert tracks.groupby("source_group_id").split.nunique().max() == 1
    assert tracks.groupby("split").generator.nunique().min() == 3
    assert tracks.equals(make_splits(records(), 42))


def test_pcm_dedup_merges_all_related_source_groups():
    source = records()
    source.loc[26, "pcm_checksum"] = source.loc[25, "pcm_checksum"]
    tracks = make_splits(source, 42)
    assert len(tracks) == 74
    assert tracks.loc[tracks.track_id.isin(["suno-0", "udio-0", "udio-1"]), "split"].nunique() == 1


def test_validator_rejects_groups_crossing_splits():
    tracks = make_splits(records(), 42)
    group = tracks.loc[tracks.generator.eq("suno"), "source_group_id"].iloc[0]
    member = tracks.index[tracks.source_group_id.eq(group)][0]
    tracks.loc[member, "split"] = "test" if tracks.loc[member, "split"] != "test" else "validation"
    with pytest.raises(ValueError, match="leakage"):
        validate(tracks)


def test_conflicting_exact_duplicate_labels_halt_training():
    source = records()
    source.loc[0, "checksum"] = source.loc[25, "checksum"]
    with pytest.raises(ValueError, match="Conflicting"):
        make_splits(source, 42)


def test_snr_and_matched_cropping():
    rng = np.random.default_rng(42)
    wave = rng.standard_normal(240000).astype(np.float32) * .05
    mixed = perturb(wave, "noise", 10, rng)
    measured = 10*np.log10(np.mean(wave ** 2) / np.mean((mixed-wave) ** 2))
    assert measured == pytest.approx(10, abs=1e-5)
    assert np.array_equal(perturb(wave, "duration", 1, rng), wave[108000:132000])
    assert segment_starts(48000, 240000, 1) == [0]


def test_track_aggregation_and_validation_threshold():
    frame = pd.DataFrame({"track_id": ["a", "a", "b"], "label": [0, 0, 1],
                          "score": [.1, .3, .7], "generator": ["human", "human", "suno"],
                          "dataset_source": ["FMA", "FMA", "SONICS"],
                          "group_id": ["g1", "g1", "g2"], "sample_id": ["a", "a", "b"],
                          "split": ["validation"]*3})
    tracks = aggregate(frame)
    assert tracks.score.to_list() == pytest.approx([.2, .7])
    threshold = threshold_for(tracks)
    assert threshold == .7
    assert metrics(tracks, threshold)["f1"] == 1
    single_source = metrics(tracks.query("label == 1"), threshold)
    assert single_source["roc_auc"] is None
    assert single_source["false_positive_rate"] is None
