"""Validation-only threshold selection and track-grouped evaluation."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)


def aggregate(clips):
    group = clips.groupby("track_id", sort=False)
    result = group[["sample_id", "label", "generator", "dataset_source", "group_id",
                    "split"]].first()
    result["score"] = group["score"].mean()
    return result.reset_index()


def threshold_for(tracks):
    precision, recall, thresholds = precision_recall_curve(tracks["label"], tracks["score"])
    f1 = (2 * precision * recall / np.maximum(precision + recall, 1e-12))[:-1]
    return float(thresholds[np.flatnonzero(np.isclose(f1, f1.max(), rtol=0., atol=1e-12))[-1]])


def metrics(frame, threshold):
    y, score = frame["label"].to_numpy(), frame["score"].to_numpy()
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    if tn + fp and tp + fn:
        fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
        delta = fpr + tpr - 1
        eer = float(np.interp(0, delta, fpr))
        roc_auc = roc_auc_score(y, score)
        pr_auc = average_precision_score(y, score)
    else:
        eer = roc_auc = pr_auc = None
    return dict(n=len(y), positives=int(tp + fn), negatives=int(tn + fp),
                threshold=float(threshold), accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                roc_auc=roc_auc, pr_auc=pr_auc, eer=eer,
                false_positive_rate=float(fp / (fp + tn)) if fp + tn else None,
                false_negative_rate=float(fn / (fn + tp)) if fn + tp else None,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def confidence_interval(tracks, replicates, seed):
    if not replicates:
        return {}
    groups = [part.index.to_numpy() for _, part in tracks.reset_index(drop=True).groupby("group_id")]
    tracks = tracks.reset_index(drop=True)
    labels, scores = tracks["label"].to_numpy(), tracks["score"].to_numpy()
    rng = np.random.default_rng(seed)
    auc = []
    for _ in range(replicates):
        picks = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(labels[picks])) == 2:
            auc.append(roc_auc_score(labels[picks], scores[picks]))
    if not auc:
        return {}
    return dict(roc_auc_ci_low=float(np.quantile(auc, .025)),
                roc_auc_ci_high=float(np.quantile(auc, .975)),
                bootstrap_replicates=len(auc))


def by_group(tracks, threshold):
    human = tracks[tracks.label.eq(0)]
    rows = []
    for generator, part in tracks[tracks.label.eq(1)].groupby("generator"):
        scored = pd.concat([human, part])
        rows.append(dict(slice="generator_vs_all_human", value=generator, **metrics(scored, threshold)))
    for source, part in tracks.groupby("dataset_source"):
        rows.append(dict(slice="dataset_source", value=source, **metrics(part, threshold)))
    return rows
