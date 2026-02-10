"""Run the full experimental pipeline: download data, baselines, TR-GNN, ablations, and plots.

Usage:
    uv run python scripts/run_all.py                           # full pipeline
    uv run python scripts/run_all.py --seeds 42 123 456        # multiple seeds
    uv run python scripts/run_all.py --configs configs/elliptic_tx.yaml  # single config
    uv run python scripts/run_all.py --skip-ablations --skip-plots
    uv run python scripts/run_all.py --skip-download            # skip data download
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets import load_dgraphfin, load_elliptic_addr, load_elliptic_tx
from src.training.trainer import Trainer
from src.utils.device import resolve_device
from src.utils.seed import set_seed

Path("results").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/pipeline.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)

ALL_CONFIGS = [
    "configs/elliptic_tx.yaml",
    "configs/elliptic_addr.yaml",
    "configs/dgraphfin.yaml",
    "configs/dgraphfin_temporal.yaml",
]

ABLATION_CONFIGS_MAP = {
    "no_time": {"use_time": False, "use_relation": True},
    "no_relation": {"use_time": True, "use_relation": False},
    "no_both": {"use_time": False, "use_relation": False},
    "focal": {"loss_type": "focal"},
    "focal_no_time": {"loss_type": "focal", "use_time": False, "use_relation": True},
    "focal_no_relation": {"loss_type": "focal", "use_time": True, "use_relation": False},
    "focal_no_both": {"loss_type": "focal", "use_time": False, "use_relation": False},
    "sum_aggr": {"aggr": "sum"},
    "depth_1": {"num_layers": 1, "num_neighbors": [15]},
    "depth_2": {"num_layers": 2, "num_neighbors": [15, 10]},
    "depth_3": {"num_layers": 3, "num_neighbors": [15, 10, 5]},
    "fanout_small": {"num_neighbors": [5, 5]},
    "fanout_medium": {"num_neighbors": [15, 10]},
    "fanout_large": {"num_neighbors": [25, 15]},
}

# Ablations only run on these configs (tx-only for Elliptic++, official for DGraphFin)
ABLATION_TARGET_CONFIGS = [
    "configs/elliptic_tx.yaml",
    "configs/dgraphfin.yaml",
]


def run_download():
    """Phase 0: Download datasets."""
    logger.info(f"{'='*60}")
    logger.info("DOWNLOADING DATA")
    logger.info(f"{'='*60}")
    from scripts.download_data import download_dgraphfin, download_elliptic

    try:
        download_elliptic()
    except Exception:
        logger.exception("Failed to download Elliptic++")

    try:
        download_dgraphfin()
    except Exception:
        logger.exception("Failed to download DGraphFin")


def load_data(cfg: dict):
    ds = cfg["dataset"]
    splits = cfg.get("splits", {})
    name = ds["name"]
    if name == "elliptic_tx":
        return load_elliptic_tx(
            ds["data_dir"],
            train_range=tuple(splits.get("train_range", [1, 34])),
            val_range=tuple(splits.get("val_range", [35, 41])),
            test_range=tuple(splits.get("test_range", [42, 49])),
            feature_scaling=ds.get("feature_scaling", "none"),
            missing_indicators=ds.get("missing_indicators", False),
        )
    elif name == "elliptic_addr":
        split_type = str(splits.get("type", "random_stratified")).lower()
        return load_elliptic_addr(
            ds["data_dir"],
            train_ratio=splits.get("train_ratio", 0.7),
            val_ratio=splits.get("val_ratio", 0.15),
            stratified=("stratified" in split_type),
            feature_scaling=ds.get("feature_scaling", "none"),
            missing_indicators=ds.get("missing_indicators", False),
        )
    elif name == "dgraphfin":
        split_type = str(splits.get("type", "")).lower()
        temporal_split = ds.get("temporal_split", False)
        if split_type:
            temporal_split = split_type == "temporal"
        return load_dgraphfin(
            ds["data_dir"],
            temporal_split=temporal_split,
            num_time_bins=ds.get("num_time_bins", 100),
            train_ratio=splits.get("train_ratio", 0.7),
            val_ratio=splits.get("val_ratio", 0.15),
            feature_scaling=ds.get("feature_scaling", "none"),
            missing_indicators=ds.get("missing_indicators", False),
            time_binning=ds.get("time_binning", "uniform"),
            add_reverse_edges=ds.get("add_reverse_edges", False),
        )
    else:
        raise ValueError(f"Unknown dataset: {name}")


def build_baselines(in_dim: int, num_relations: int, cfg: dict) -> dict:
    from src.models import MLP, DeepMLP, GraphSAGEModel, RGCNModel

    mc = cfg["model"]
    hidden = mc["hidden_dim"]
    layers = mc["num_layers"]
    dropout = mc["dropout"]
    return {
        "mlp": MLP(in_dim, hidden, 2, dropout),
        "deep_mlp": DeepMLP(in_dim, hidden_dim=256, out_dim=2, num_layers=2, dropout=dropout),
        "graphsage": GraphSAGEModel(in_dim, hidden, 2, layers, dropout),
        "rgcn": RGCNModel(in_dim, hidden, 2, num_relations, layers, dropout),
    }


def build_trgnn(
    data,
    cfg: dict,
        use_relation: bool = True,
        use_time: bool = True,
        num_layers: int | None = None,
        aggr: str | None = None,
        time_encoding: str | None = None,
        attn_heads: int | None = None,
) -> TRGNN:
    from src.models import TRGNN

    mc = cfg["model"]
    return TRGNN(
        in_dim=data.x.size(1),
        hidden_dim=mc["hidden_dim"],
        out_dim=data.num_classes,
        num_relations=data.num_relations,
        num_time_steps=data.num_time_steps,
        rel_dim=mc.get("rel_dim", 32),
        time_dim=mc.get("time_dim", 32),
        num_layers=num_layers or mc["num_layers"],
        dropout=mc["dropout"],
        aggr=aggr or mc.get("aggr", "mean"),
        time_encoding=time_encoding or mc.get("time_encoding", "absolute"),
        attn_heads=attn_heads or mc.get("attn_heads", 4),
        use_relation=use_relation,
        use_time=use_time,
    )


def make_trainer(
    model,
    data,
    cfg: dict,
    results_dir: str,
    run_name: str | None = None,
    device: str | None = None,
) -> Trainer:
    tc = cfg["training"]
    return Trainer(
        model=model,
        data=data,
        lr=tc["lr"],
        weight_decay=tc["weight_decay"],
        epochs=tc["epochs"],
        patience=tc["patience"],
        batch_size=tc["batch_size"],
        num_neighbors=tc.get("num_neighbors", [15, 10]),
        loss_type=tc.get("loss_type", "weighted_ce"),
        focal_alpha=tc.get("focal_alpha", 0.25),
        focal_gamma=tc.get("focal_gamma", 2.0),
        class_balance_beta=tc.get("class_balance_beta", 0.9999),
        sampler_type=tc.get("sampler_type", "standard"),
        sampler_pos_fraction=tc.get("sampler_pos_fraction", 0.5),
        eval_mode=tc.get("eval_mode", "transductive"),
        device=device,
        results_dir=results_dir,
        run_name=run_name,
    )


def run_baselines(config_path: str, seeds: list[int], device: str):
    """Phase 1: Run MLP, GraphSAGE, R-GCN on one config."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    config_name = Path(config_path).stem
    results_dir = cfg.get("results_dir", f"results/{config_name}")
    logger.info(f"{'='*60}")
    logger.info(f"BASELINES — {config_name}")
    logger.info(f"{'='*60}")

    for seed in seeds:
        set_seed(seed)
        data = load_data(cfg)
        logger.info(f"[{config_name}] Dataset:\n{data.summary()}")

        models = build_baselines(data.x.size(1), data.num_relations, cfg)
        for name, model in models.items():
            # Ensure each model run starts from the same RNG state for this seed.
            set_seed(seed)
            run_name = f"{config_name}/{name}_seed{seed}"
            logger.info(f"[{config_name}] Training {name} (seed={seed})")
            trainer = make_trainer(model, data, cfg, results_dir, run_name=run_name, device=device)
            results = trainer.train()
            trainer.save_results(results, f"{name}_seed{seed}")
            trainer.save_model(f"{name}_seed{seed}")
            trainer.save_embeddings(f"{name}_seed{seed}")
            trainer.close()
            logger.info(f"[{config_name}] {name} test: {results['test_metrics']}")


def run_trgnn(config_path: str, seeds: list[int], device: str):
    """Phase 2: Run TR-GNN on one config."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    config_name = Path(config_path).stem
    results_dir = cfg.get("results_dir", f"results/{config_name}")
    logger.info(f"{'='*60}")
    logger.info(f"TR-GNN — {config_name}")
    logger.info(f"{'='*60}")

    for seed in seeds:
        set_seed(seed)
        data = load_data(cfg)

        model = build_trgnn(data, cfg)
        run_name = f"{config_name}/trgnn_seed{seed}"
        logger.info(f"[{config_name}] Training TR-GNN (seed={seed})")
        trainer = make_trainer(model, data, cfg, results_dir, run_name=run_name, device=device)
        results = trainer.train()
        trainer.save_results(results, f"trgnn_seed{seed}")
        trainer.save_model(f"trgnn_seed{seed}")
        trainer.save_embeddings(f"trgnn_seed{seed}")
        trainer.close()
        logger.info(f"[{config_name}] TR-GNN test: {results['test_metrics']}")


def run_ablations(config_path: str, seed: int, device: str):
    """Phase 3: Run TR-GNN ablation variants on one config."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    config_name = Path(config_path).stem
    results_dir = cfg.get("results_dir", f"results/{config_name}")
    tc = cfg["training"]

    logger.info(f"{'='*60}")
    logger.info(f"ABLATIONS — {config_name}")
    logger.info(f"{'='*60}")

    set_seed(seed)
    data = load_data(cfg)

    for abl_name, abl in ABLATION_CONFIGS_MAP.items():
        logger.info(f"[{config_name}] Ablation: {abl_name}")
        # Ensure each ablation run starts from the same RNG state.
        set_seed(seed)
        num_layers = abl.get("num_layers", cfg["model"]["num_layers"])
        num_neighbors = abl.get("num_neighbors", tc.get("num_neighbors", [15, 10]))
        loss_type = abl.get("loss_type", tc.get("loss_type", "weighted_ce"))
        aggr = abl.get("aggr", cfg["model"].get("aggr", "mean"))
        time_encoding = abl.get("time_encoding", cfg["model"].get("time_encoding", "absolute"))
        attn_heads = abl.get("attn_heads", cfg["model"].get("attn_heads", 4))

        model = build_trgnn(
            data, cfg,
            use_relation=abl.get("use_relation", True),
            use_time=abl.get("use_time", True),
            num_layers=num_layers,
            aggr=aggr,
            time_encoding=time_encoding,
            attn_heads=attn_heads,
        )
        run_name = f"{config_name}/ablation_{abl_name}_seed{seed}"
        trainer = Trainer(
            model=model,
            data=data,
            lr=tc["lr"],
            weight_decay=tc["weight_decay"],
            epochs=tc["epochs"],
            patience=tc["patience"],
            batch_size=tc["batch_size"],
            num_neighbors=num_neighbors,
            loss_type=loss_type,
            focal_alpha=tc.get("focal_alpha", 0.25),
            focal_gamma=tc.get("focal_gamma", 2.0),
            class_balance_beta=tc.get("class_balance_beta", 0.9999),
            sampler_type=tc.get("sampler_type", "standard"),
            sampler_pos_fraction=tc.get("sampler_pos_fraction", 0.5),
            eval_mode=tc.get("eval_mode", "transductive"),
            device=device,
            results_dir=results_dir,
            run_name=run_name,
        )
        results = trainer.train()
        trainer.save_results(results, f"ablation_{abl_name}_seed{seed}")
        trainer.save_embeddings(f"ablation_{abl_name}_seed{seed}")
        trainer.close()
        logger.info(f"[{config_name}] Ablation {abl_name}: {results['test_metrics']}")


def run_plots():
    """Phase 4: Generate all plots and tables."""
    logger.info(f"{'='*60}")
    logger.info("GENERATING PLOTS & TABLES")
    logger.info(f"{'='*60}")

    # Import inline to avoid matplotlib import at top level
    from scripts.plot_results import (
        load_results,
        make_results_table,
        plot_ablation_deltas,
        plot_confusion_matrices,
        plot_metric_comparison,
        plot_roc_pr_curves,
        plot_training_curves,
        plot_tsne_embeddings,
    )

    root = Path("results")
    if not root.exists():
        logger.warning("No results directory found, skipping plots")
        return

    docs_fig_dir = Path("docs") / "figures"
    docs_fig_dir.mkdir(parents=True, exist_ok=True)

    def mirror_report_figures(config_name: str, fig_dir: Path):
        """Mirror generated plots to docs/figures with stable prefixed names."""
        for png_path in sorted(fig_dir.glob("*.png")):
            target = docs_fig_dir / f"{config_name}_{png_path.name}"
            shutil.copy2(png_path, target)
        logger.info(f"Mirrored plots to {docs_fig_dir} for {config_name}")

    for subdir in sorted(root.iterdir()):
        if subdir.is_dir() and subdir.name != "figures":
            results = load_results(subdir)
            if results:
                logger.info(f"Plotting {subdir.name} ({len(results)} runs)")
                fig_dir = subdir / "figures"
                plot_training_curves(results, fig_dir)
                make_results_table(results, fig_dir)
                plot_metric_comparison(results, fig_dir)
                plot_roc_pr_curves(results, fig_dir)
                plot_ablation_deltas(results, fig_dir)
                plot_confusion_matrices(results, fig_dir)
                plot_tsne_embeddings(subdir, fig_dir)
                mirror_report_figures(subdir.name, fig_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Run the full experimental pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run python scripts/run_all.py                              # full pipeline
  uv run python scripts/run_all.py --seeds 42 123 456           # 3 seeds
  uv run python scripts/run_all.py --configs configs/elliptic_tx.yaml  # one dataset
  uv run python scripts/run_all.py --skip-download --skip-ablations    # skip phases
  uv run python scripts/run_all.py --only baselines             # single phase
        """,
    )
    parser.add_argument(
        "--configs", type=str, nargs="+", default=None,
        help="Config files to run (default: all 4 configs)",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42],
        help="Random seeds for runs (default: 42)",
    )
    parser.add_argument(
        "--ablation-seed", type=int, default=42,
        help="Seed for ablation experiments (single seed, default: 42)",
    )
    parser.add_argument(
        "--only", type=str, choices=["baselines", "trgnn", "ablations", "plots"],
        help="Run only a specific phase",
    )
    parser.add_argument("--skip-download", action="store_true", help="Skip data download")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-trgnn", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device target for all training phases (default: auto)",
    )
    args = parser.parse_args()

    configs = args.configs or ALL_CONFIGS
    Path("results").mkdir(exist_ok=True)

    device = resolve_device(args.device)
    logger.info(f"Device: {device}")
    logger.info(f"Configs: {configs}")
    logger.info(f"Seeds: {args.seeds}")

    t0 = time.time()

    # Phase 0: Download data
    if args.only is None and not args.skip_download:
        try:
            run_download()
        except Exception:
            logger.exception("Data download failed")

    # Phase 1: Baselines
    if args.only in (None, "baselines") and not args.skip_baselines:
        for config_path in configs:
            if not Path(config_path).exists():
                logger.warning(f"Config not found: {config_path}, skipping")
                continue
            try:
                run_baselines(config_path, args.seeds, str(device))
            except Exception:
                logger.exception(f"Failed baselines for {config_path}")

    # Phase 2: TR-GNN
    if args.only in (None, "trgnn") and not args.skip_trgnn:
        for config_path in configs:
            if not Path(config_path).exists():
                logger.warning(f"Config not found: {config_path}, skipping")
                continue
            try:
                run_trgnn(config_path, args.seeds, str(device))
            except Exception:
                logger.exception(f"Failed TR-GNN for {config_path}")

    # Phase 3: Ablations (only on target configs)
    if args.only in (None, "ablations") and not args.skip_ablations:
        ablation_configs = [c for c in configs if c in ABLATION_TARGET_CONFIGS]
        for config_path in ablation_configs:
            if not Path(config_path).exists():
                logger.warning(f"Config not found: {config_path}, skipping")
                continue
            try:
                run_ablations(config_path, args.ablation_seed, str(device))
            except Exception:
                logger.exception(f"Failed ablations for {config_path}")

    # Phase 4: Plots
    if args.only in (None, "plots") and not args.skip_plots:
        try:
            run_plots()
        except Exception:
            logger.exception("Failed to generate plots")

    elapsed = time.time() - t0
    logger.info(f"Pipeline complete. Total elapsed: {elapsed:.0f}s")


if __name__ == "__main__":
    main()
