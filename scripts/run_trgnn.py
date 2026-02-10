"""Run TR-GNN experiments for a given config."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets import load_dgraphfin, load_elliptic_addr, load_elliptic_tx
from src.training.trainer import Trainer
from src.utils.device import resolve_device
from src.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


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


def main():
    parser = argparse.ArgumentParser(description="Run TR-GNN experiments")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds")
    parser.add_argument("--use_relation", type=int, default=1, help="Use relation encoding (0/1)")
    parser.add_argument("--use_time", type=int, default=1, help="Use time encoding (0/1)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device target (default: auto)",
    )
    args = parser.parse_args()
    device = resolve_device(args.device)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    for seed in args.seeds:
        set_seed(seed)
        logger.info(f"=== Seed {seed} ===")

        data = load_data(cfg)
        logger.info(f"Dataset loaded:\n{data.summary()}")

        mc = cfg["model"]
        from src.models import TRGNN
        model = TRGNN(
            in_dim=data.x.size(1),
            hidden_dim=mc["hidden_dim"],
            out_dim=data.num_classes,
            num_relations=data.num_relations,
            num_time_steps=data.num_time_steps,
            rel_dim=mc.get("rel_dim", 32),
            time_dim=mc.get("time_dim", 32),
            num_layers=mc["num_layers"],
            dropout=mc["dropout"],
            aggr=mc.get("aggr", "mean"),
            time_encoding=mc.get("time_encoding", "absolute"),
            attn_heads=mc.get("attn_heads", 4),
            use_relation=bool(args.use_relation),
            use_time=bool(args.use_time),
        )

        suffix = ""
        if not args.use_relation:
            suffix += "_norel"
        if not args.use_time:
            suffix += "_notime"

        run_name = f"trgnn{suffix}_seed{seed}"
        tc = cfg["training"]
        trainer = Trainer(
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
            results_dir=cfg.get("results_dir", "results"),
            run_name=run_name,
        )

        results = trainer.train()
        trainer.save_results(results, run_name)
        trainer.save_model(run_name)
        trainer.save_embeddings(run_name)
        trainer.close()
        logger.info(f"TR-GNN{suffix} done: {results['test_metrics']}")


if __name__ == "__main__":
    main()
