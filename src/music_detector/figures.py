"""Produce report figures from saved measurements and real checkpoint inference."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from .data import read_manifest

COLORS = ["#4b5290", "#d17360", "#448e85", "#8d63aa", "#af8a36"]
LABELS = {"mfcc": "MFCC + LR", "metadata": "Metadata + LR", "cnn": "Mel CNN",
          "frozen_ast": "Frozen AST + LR", "tuned_ast": "AST final-block tuning"}


def available(path):
    return pd.read_csv(path) if path.exists() else None


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_figures(manifest, run, cfg, cache_path, ast_path, device, with_umap):
    from .experiments import check_run_profile

    check_run_profile(manifest, run, cfg)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15, palette=COLORS)
    folder = run / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    frame = read_manifest(manifest)
    stats = frame.groupby(["generator", "dataset_source", "split"]).size().rename("tracks").reset_index()
    stats.to_csv(folder / "dataset_distribution.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    sns.barplot(stats, x="generator", y="tracks", hue="split", errorbar=None, ax=axes[0])
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set(xlabel="", ylabel="Original tracks")
    sns.boxplot(frame, x="dataset_source", y="duration", ax=axes[1], color=COLORS[2])
    axes[1].set(xlabel="", ylabel="Original duration (s)")
    save(fig, folder, "dataset_distribution")

    table = available(run / "metrics" / "performance.csv")
    if table is not None:
        data = table.assign(Detector=table.model.map(LABELS))
        fig, ax = plt.subplots(figsize=(8, 3.8))
        display = data.melt(id_vars="Detector", value_vars=["roc_auc", "f1", "accuracy"],
                            var_name="Metric", value_name="Score")
        display["Metric"] = display["Metric"].map({"roc_auc":"ROC-AUC", "f1":"F1", "accuracy":"Accuracy"})
        sns.barplot(display, y="Detector", x="Score", hue="Metric", orient="h", ax=ax)
        ax.set(xlim=(0, 1.02), ylabel="", xlabel="Held-out track score")
        sns.move_legend(ax, "upper center", bbox_to_anchor=(.5, -.17), ncol=3,
                        title=None, frameon=False)
        save(fig, folder, "model_comparison")

        fig, ax = plt.subplots(figsize=(5.5, 4.4))
        roc_points = []
        for model in table.model:
            pred = pd.read_csv(run / "predictions" / f"{model}_tracks.csv")
            fpr, tpr, thresholds = roc_curve(pred.label, pred.score)
            roc_points.extend(dict(model=model, fpr=x, tpr=y, threshold=t)
                              for x, y, t in zip(fpr, tpr, thresholds, strict=True))
            value = table.set_index("model").loc[model, "roc_auc"]
            ax.plot(fpr, tpr, label=f"{LABELS[model]} ({value:.3f})")
        pd.DataFrame(roc_points).to_csv(folder / "roc_curves.csv", index=False)
        ax.plot([0, 1], [0, 1], color=".5", linestyle="--")
        ax.legend(loc="lower right", frameon=True)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
        save(fig, folder, "roc_curves")

        fig, axes = plt.subplots(1, len(table), figsize=(2.65*len(table), 3), squeeze=False)
        for ax, row in zip(axes.flat, table.itertuples(), strict=True):
            sns.heatmap([[row.tn, row.fp], [row.fn, row.tp]], annot=True, fmt="d",
                        square=True, cmap="Blues", cbar=False, ax=ax,
                        xticklabels=["Human", "AI"], yticklabels=["Human", "AI"])
            ax.set(title=LABELS[row.model], xlabel="Prediction")
        axes[0, 0].set_ylabel("Reference label")
        save(fig, folder, "confusion_matrices")

    histories = [(m, available(run / "metrics" / f"{m}_history.csv")) for m in ("cnn", "tuned_ast")]
    histories = [(m, h) for m, h in histories if h is not None]
    if histories:
        fig, axes = plt.subplots(1, len(histories), figsize=(4.4*len(histories), 3.5), squeeze=False)
        for ax, (model, history) in zip(axes.flat, histories, strict=True):
            for key, label in [("train_loss","Training"), ("validation_loss","Validation")]:
                ax.plot(history.epoch, history[key], marker="o", label=label)
            ax.set(title=LABELS[model], xlabel="Epoch", ylabel="Binary cross-entropy")
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.legend()
        save(fig, folder, "loss_curves")

    cross = available(run / "metrics" / "cross_generator.csv")
    if cross is not None:
        model = "frozen_ast" if "frozen_ast" in set(cross.model) else cross.model.iloc[0]
        core = cross[cross.model.eq(model) & ~cross.scenario.str.startswith("budget_")]
        if not core.empty:
            grid = core.pivot(index="scenario", columns="test_generator", values="roc_auc")
            holdout = core.pivot(index="scenario", columns="test_generator", values="held_out")
            annotations = grid.map(lambda score: f"{score:.3f}" if pd.notna(score) else "")
            annotations = annotations.mask(holdout.eq(True), annotations + "*")
            grid.index = [s.replace("caps_without_", "Caps excluding ").replace("StableAudioOpen", "Stable Audio Open")
                          if s.startswith("caps_") else s.capitalize() + " only" for s in grid.index]
            grid.columns = [g.replace("StableAudioOpen", "Stable Audio Open")
                            if g not in ("suno", "udio") else g.capitalize() for g in grid.columns]
            fig, ax = plt.subplots(figsize=(max(6.5, len(grid.columns)), max(3.5, len(grid)*.59)))
            sns.heatmap(grid, annot=annotations.to_numpy(), fmt="", vmin=min(.5, grid.min().min()),
                        vmax=1, cmap="viridis",
                        cbar_kws={"label": "Track ROC-AUC"}, ax=ax)
            ax.set(title=LABELS[model], xlabel="Test generator (* held out from fit and validation)",
                   ylabel="Training scenario")
            save(fig, folder, "cross_generator")

    robust = available(run / "metrics" / "robustness.csv")
    if robust is not None:
        dimensions = {"mp3":"MP3 bitrate (kbps)", "noise":"SNR (dB)", "duration":"Audio content (s)",
                      "pitch":"Pitch shift (semitones)", "stretch":"Playback rate multiplier"}
        for name, xlabel in dimensions.items():
            part = robust[robust.condition.eq(name)].assign(model_label=lambda x: x.model.map(LABELS))
            if not len(part):
                continue
            fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
            for ax, metric, ylabel in zip(axes, ("roc_auc", "f1"), ("Track ROC-AUC", "Track F1"), strict=True):
                for model, group in part.groupby("model_label", sort=False):
                    group = group.sort_values("level")
                    line = ax.plot(group.level, group[metric], marker="o", label=model)[0]
                    clean = robust[robust.model.eq(group.model.iloc[0]) & robust.condition.eq("clean")][metric]
                    if not clean.empty:
                        ax.axhline(clean.iloc[0], linestyle=":", color=line.get_color(), alpha=.55)
                ax.set(xlabel=xlabel, ylabel=ylabel, ylim=(-.02, 1.03), xticks=sorted(part.level.unique()))
            axes[0].legend(fontsize="small")
            fig.suptitle("Dotted lines show clean-audio baselines.", fontsize="medium")
            save(fig, folder, f"robustness_{name}")

    aug = available(run / "metrics" / "augmentation.csv")
    if aug is not None:
        display = aug.copy()
        display["Training"] = display.augmented.map({True:"With augmentation", False:"Clean training"})
        fig, axes = plt.subplots(1, display.scenario.nunique(), figsize=(8.5, 3.5), squeeze=False)
        for ax, (scenario, part) in zip(axes.flat, display.groupby("scenario"), strict=True):
            sns.barplot(part, x="condition", y="roc_auc", hue="Training", errorbar=None, ax=ax)
            ax.set(title=scenario.replace("_", " "), ylabel="ROC-AUC", xlabel="", ylim=(0, 1.02))
        save(fig, folder, "augmentation")

    if table is not None and "cnn" in set(table.model):
        from .demo import LocalDetector, timeline_plot
        candidate = frame[frame.split.eq("test") & frame.duration.ge(30)].sort_values("sample_id")
        if len(candidate):
            example = candidate.iloc[len(candidate)//2]
            detector = LocalDetector(run / "checkpoints", ast_path, device)
            names = [name for name in ("mfcc", "cnn") if name in detector.available]
            _, timeline, _ = detector.infer(example.file_path, names, max_segments=24)
            timeline.insert(0, "track_id", example.track_id)
            timeline.insert(1, "label", example.label)
            timeline.to_csv(folder / "prediction_timeline.csv", index=False)
            save(timeline_plot(timeline, names), folder, "prediction_timeline")

    if with_umap:
        from umap import UMAP
        from .experiments import build_clean
        from .models import device_for, initialize
        initialize(cfg["seed"])
        cache, rows = build_clean(frame, cache_path, cfg, ["frozen_ast"], ast_path, device_for(device))
        embedded = pd.DataFrame(cache["embedding"]).assign(track_id=rows.track_id.to_numpy())
        embedded = embedded.groupby("track_id").mean()
        points = UMAP(n_neighbors=min(15, len(embedded)-1), random_state=cfg["seed"],
                      n_jobs=1).fit_transform(embedded)
        coords = pd.DataFrame(points, columns=["UMAP 1", "UMAP 2"]).assign(track_id=embedded.index)
        coords = coords.merge(frame[["track_id", "label", "generator", "dataset_source", "split"]])
        coords["Class"] = coords.label.map({0:"Human", 1:"AI"})
        coords.to_csv(folder / "umap.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, field in zip(axes, ("Class", "generator", "dataset_source"), strict=True):
            sns.scatterplot(coords, x="UMAP 1", y="UMAP 2", hue=field, s=13, linewidth=0,
                            alpha=.75, ax=ax)
            ax.legend(fontsize="x-small")
        save(fig, folder, "umap")
