"""Create source-confound diagnostics and inspect actual prediction errors."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

from .audio import NATIVE, load_audio, make_segments
from .data import read_manifest
from .metrics import metrics


def audit(manifest, run, cfg, ast_path, backend):
    from .demo import LocalDetector
    from .experiments import check_run_profile

    check_run_profile(manifest, run, cfg)
    frame = read_manifest(manifest)
    folder = run / "metrics"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for identity, cohort in frame.groupby(["dataset_source", "generator", "label"], sort=True):
        for attr in ["duration", "original_sample_rate", "original_channels", "container_bitrate"]:
            for percentile in (.1, .5, .9):
                rows.append(dict(dataset_source=identity[0], generator=identity[1], label=identity[2],
                                 variable=attr, percentile=percentile,
                                 value=cohort[attr].quantile(percentile), n=len(cohort)))
    pd.DataFrame(rows).to_csv(folder / "metadata_quantiles.csv", index=False)
    for field in ("audio_format", "genre", "language"):
        if field in frame:
            dist = frame.groupby(["dataset_source", "label", field], dropna=False).size()
            dist.rename("tracks").reset_index().to_csv(folder / f"distribution_{field}.csv", index=False)

    test = frame[frame.split.eq("test")]
    rows = []
    acoustic = []
    for track in test.itertuples(index=False):
        wave, rate = load_audio(track.file_path)
        for offset, signal in make_segments(wave, rate, cfg["segment_seconds"], cfg["clips_per_track"]):
            rms_db = 20 * np.log10(max(1e-8, float(np.sqrt(np.mean(signal.astype(np.float64)**2)))))
            acoustic.append(dict(track_id=track.track_id, label=track.label,
                                 dataset_source=track.dataset_source, generator=track.generator,
                                 offset_seconds=offset, rms_dbfs=rms_db,
                                 below_minus_60_dbfs=float(np.mean(np.abs(signal) < .001)),
                                 shortfall_seconds=max(0., cfg["segment_seconds"] - len(signal)/NATIVE)))
    acoustic = pd.DataFrame(acoustic)
    acoustic.to_csv(folder / "test_audio_statistics.csv", index=False)
    acoustic.groupby(["dataset_source", "label"])[
        ["rms_dbfs", "below_minus_60_dbfs", "shortfall_seconds"]
    ].median().reset_index().to_csv(folder / "test_audio_statistics_by_source.csv", index=False)
    candidate_files = sorted((run / "predictions").glob("*_tracks.csv"))
    cohorts = {
        "original_mp3": set(test[test.audio_format.isin(["MPEG", "MP3"])].track_id),
        "full_10s_window": set(acoustic.groupby("track_id").shortfall_seconds.max().loc[lambda s:s.eq(0)].index),
    }
    mistakes = []
    for path in candidate_files:
        model = path.name.removesuffix("_tracks.csv")
        info = json.loads((run / "checkpoints" / f"{model}.json").read_text(encoding="utf-8"))
        threshold = info["threshold"]
        scores = pd.read_csv(path)
        for name, ids in cohorts.items():
            subset = scores[scores.track_id.isin(ids)]
            if set(subset.label) == {0, 1}:
                rows.append(dict(model=model, control=name, **metrics(subset, threshold)))
        errors = scores[scores.score.ge(threshold) != scores.label.astype(bool)].copy()
        errors["model"] = model
        errors["threshold"] = threshold
        errors["distance_from_threshold"] = (errors.score - threshold).abs()
        errors["predicted_label"] = errors.score.ge(threshold).astype(int)
        mistakes.append(errors)
    pd.DataFrame(rows).to_csv(folder / "bias_controls.csv", index=False)
    if mistakes:
        wrong = pd.concat(mistakes).merge(test[["track_id", "audio_format", "original_sample_rate",
                                                "original_channels", "container_bitrate", "duration",
                                                "genre", "language"]], on="track_id", how="left")
        wrong.sort_values(["model", "distance_from_threshold"], ascending=[True, False]).to_csv(
            folder / "failure_cases.csv", index=False)

    eligible = test[test.duration.ge(cfg["segment_seconds"])].sort_values("sample_id")
    example = (eligible if len(eligible) else test).iloc[(len(eligible) or len(test))//4]
    detector = LocalDetector(run / "checkpoints", ast_path, backend)
    measurements = []
    for name in detector.available:
        started = perf_counter()
        _, timeline, _ = detector.infer(example.file_path, [name], max_segments=None)
        cold = perf_counter() - started
        times = []
        for _ in range(5):
            started = perf_counter()
            detector.infer(example.file_path, [name], max_segments=None)
            times.append(1000 * (perf_counter() - started))
        measurements.append(dict(model=name, track_id=example.track_id, num_clips=len(timeline),
                                 device=str(detector.device), first_call_ms=1000*cold,
                                 warm_median_ms=float(np.median(times)),
                                 repeats=len(times)))
    pd.DataFrame(measurements).to_csv(folder / "end_to_end_inference.csv", index=False)
