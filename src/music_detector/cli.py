"""Entry points for reproducible detector experiments."""
import argparse
from pathlib import Path
import os
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/research/manifest.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/features"))
    parser.add_argument("--out", type=Path, default=Path("results/pilot"))
    parser.add_argument("--ast-path", type=Path, default=Path("data/pretrained/ast"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("inventory", type=Path)
    subs.add_parser("validate")
    train = subs.add_parser("train")
    names = ["mfcc", "metadata", "cnn", "frozen_ast", "tuned_ast"]
    train.add_argument("--models", nargs="+", choices=names, default=names)
    smoke = subs.add_parser("smoke")
    smoke.add_argument("--models", nargs="+", choices=names, default=["mfcc", "cnn"])
    smoke.add_argument("--tracks-per-stratum", type=int, default=3)
    cross = subs.add_parser("cross")
    cross.add_argument("--models", nargs="+", choices=names, default=["mfcc", "cnn", "frozen_ast"])
    robust = subs.add_parser("robustness")
    robust.add_argument("--models", nargs="+", choices=names, default=["mfcc", "cnn"])
    robust.add_argument("--full", action="store_true")
    subs.add_parser("augmentation")
    subs.add_parser("audit")
    figures = subs.add_parser("figures")
    figures.add_argument("--umap", action="store_true")
    demo = subs.add_parser("demo")
    demo.add_argument("--port", type=int, default=7860)
    demo.add_argument("--matched-out", type=Path, help="Directory containing the matched run and checkpoints")
    args = parser.parse_args()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if args.command == "prepare":
        from .data import prepare
        prepare(args.inventory, args.manifest, cfg["seed"], cfg["workers"])
    elif args.command == "validate":
        from .data import read_manifest
        print(f"{len(read_manifest(args.manifest))} leakage-checked tracks")
    elif args.command == "figures":
        from .figures import make_figures
        make_figures(args.manifest, args.out, cfg, args.cache, args.ast_path, args.device, args.umap)
    elif args.command == "audit":
        from .audit import audit
        audit(args.manifest, args.out, cfg, args.ast_path, args.device)
    elif args.command == "demo":
        from .demo import make_app
        make_app(args.out / "checkpoints", args.ast_path, args.device, args.matched_out).launch(
            server_name="127.0.0.1", server_port=args.port, share=False, show_error=True)
    else:
        from .experiments import augmentation_suite, cross_suite, robustness_suite, train_suite
        prefix = [args.manifest, args.out, cfg]
        suffix = [args.device, args.ast_path, args.cache]
        if args.command == "smoke":
            from .data import read_manifest
            if args.tracks_per_stratum < 1:
                parser.error("--tracks-per-stratum must be positive")
            small = (read_manifest(args.manifest).sort_values("sample_id")
                     .groupby(["split", "generator"], group_keys=False).head(args.tracks_per_stratum))
            smoke_dir = args.out / "smoke"
            smoke_dir.mkdir(parents=True, exist_ok=True)
            manifest = smoke_dir / "manifest.csv"
            small.to_csv(manifest, index=False)
            cfg.update(epochs=1, ast_epochs=1, clips_per_track=1, bootstrap=0)
            train_suite(manifest, smoke_dir, cfg, args.models, *suffix)
        elif args.command == "train":
            train_suite(*prefix, args.models, *suffix)
        elif args.command == "cross":
            cross_suite(*prefix, args.models, *suffix)
        elif args.command == "robustness":
            robustness_suite(*prefix, args.models, *suffix, args.full)
        elif args.command == "augmentation":
            augmentation_suite(*prefix, args.device, args.cache)


if __name__ == "__main__":
    main()
