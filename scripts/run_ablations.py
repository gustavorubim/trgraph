"""Run ablation studies for TR-GNN."""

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


ABLATION_CONFIGS = {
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


def main():
    parser = argparse.ArgumentParser(description="TR-GNN ablation studies")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--ablations", type=str, nargs="+", default=list(ABLATION_CONFIGS.keys()))
    parser.add_argument("--seed", type=int, default=42)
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

    set_seed(args.seed)
    data = load_data(cfg)
    logger.info(f"Dataset loaded:\n{data.summary()}")

    mc = cfg["model"]
    tc = cfg["training"]

    for abl_name in args.ablations:
        if abl_name not in ABLATION_CONFIGS:
            logger.warning(f"Unknown ablation: {abl_name}, skipping")
            continue

        abl = ABLATION_CONFIGS[abl_name]
        logger.info(f"--- Ablation: {abl_name} ---")
        # Reset run RNG so each ablation variant starts from an identical seed state.
        set_seed(args.seed)

        num_layers = abl.get("num_layers", mc["num_layers"])
        num_neighbors = abl.get("num_neighbors", tc.get("num_neighbors", [15, 10]))
        loss_type = abl.get("loss_type", tc.get("loss_type", "weighted_ce"))
        aggr = abl.get("aggr", mc.get("aggr", "mean"))
        time_encoding = abl.get("time_encoding", mc.get("time_encoding", "absolute"))
        attn_heads = abl.get("attn_heads", mc.get("attn_heads", 4))

        from src.models import TRGNN
        model = TRGNN(
            in_dim=data.x.size(1),
            hidden_dim=mc["hidden_dim"],
            out_dim=data.num_classes,
            num_relations=data.num_relations,
            num_time_steps=data.num_time_steps,
            rel_dim=mc.get("rel_dim", 32),
            time_dim=mc.get("time_dim", 32),
            num_layers=num_layers,
            dropout=mc["dropout"],
            aggr=aggr,
            time_encoding=time_encoding,
            attn_heads=attn_heads,
            use_relation=abl.get("use_relation", True),
            use_time=abl.get("use_time", True),
        )

        run_name = f"ablation_{abl_name}_seed{args.seed}"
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
            results_dir=cfg.get("results_dir", "results"),
            run_name=run_name,
        )

        results = trainer.train()
        trainer.save_results(results, run_name)
        trainer.save_embeddings(run_name)
        trainer.close()
        logger.info(f"Ablation {abl_name}: {results['test_metrics']}")


if __name__ == "__main__":
    main()
