"""Run one-at-a-time (OAT) intervention studies for TR-GNN."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets import load_dgraphfin, load_elliptic_addr, load_elliptic_tx
from src.utils.device import resolve_device
from src.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RUNS_HEADER = [
    "study_name",
    "stage",
    "mode",
    "intervention_id",
    "cumulative_label",
    "config_key",
    "config_path",
    "seed",
    "run_id",
    "status",
    "result_path",
    "config_hash",
    "auroc",
    "ap",
    "f1",
    "recall@100",
    "recall@1000",
    "error",
]

REQUIRED_MANIFEST_KEYS = {
    "study_name",
    "base_configs",
    "seeds_screen",
    "seeds_confirm",
    "metric_policy",
    "interventions",
    "decision_policy",
    "cumulative_policy",
    "execution",
}


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy merge of nested dicts."""
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def flatten_patch_keys(patch: dict[str, Any], prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for k, v in patch.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            keys |= flatten_patch_keys(v, path)
        else:
            keys.add(path)
    return keys


def diff_config_keys(base: dict[str, Any], variant: dict[str, Any], prefix: str = "") -> set[str]:
    keys: set[str] = set()
    all_keys = set(base.keys()) | set(variant.keys())
    for key in all_keys:
        path = f"{prefix}.{key}" if prefix else str(key)
        b_val = base.get(key)
        v_val = variant.get(key)
        if isinstance(b_val, dict) and isinstance(v_val, dict):
            keys |= diff_config_keys(b_val, v_val, path)
        elif b_val != v_val:
            keys.add(path)
    return keys


def oat_guard(base_cfg: dict[str, Any], variant_cfg: dict[str, Any], intervention_patch: dict[str, Any]) -> bool:
    """Validate that a variant differs only by its declared intervention patch."""
    changed = diff_config_keys(base_cfg, variant_cfg)
    allowed = flatten_patch_keys(intervention_patch)
    return bool(changed) and changed.issubset(allowed)


def _sanitize_label(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_+.-]", "_", value)


def _config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_manifest(manifest: dict[str, Any]) -> None:
    missing = REQUIRED_MANIFEST_KEYS - set(manifest.keys())
    if missing:
        raise ValueError(f"Missing required manifest keys: {sorted(missing)}")

    base_configs = manifest["base_configs"]
    if not isinstance(base_configs, dict) or "official" not in base_configs or "temporal" not in base_configs:
        raise ValueError("base_configs must contain 'official' and 'temporal' config paths.")

    if not manifest["interventions"]:
        raise ValueError("Manifest must define at least one intervention.")

    for intervention_id, spec in manifest["interventions"].items():
        if "patch" not in spec:
            raise ValueError(f"Intervention '{intervention_id}' must include a 'patch' map.")


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest = load_yaml(path)
    validate_manifest(manifest)
    return manifest


def apply_intervention(cfg: dict[str, Any], intervention_spec: dict[str, Any]) -> dict[str, Any]:
    patch = intervention_spec.get("patch", {})
    return deep_merge(cfg, patch)


def load_data_from_cfg(cfg: dict[str, Any]):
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
    if name == "elliptic_addr":
        split_type = str(splits.get("type", "random_stratified")).lower()
        return load_elliptic_addr(
            ds["data_dir"],
            train_ratio=splits.get("train_ratio", 0.7),
            val_ratio=splits.get("val_ratio", 0.15),
            stratified=("stratified" in split_type),
            feature_scaling=ds.get("feature_scaling", "none"),
            missing_indicators=ds.get("missing_indicators", False),
        )
    if name == "dgraphfin":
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
    raise ValueError(f"Unknown dataset: {name}")


def build_trgnn_from_cfg(cfg: dict[str, Any], data):
    from src.models.trgnn import TRGNN

    mc = cfg["model"]
    return TRGNN(
        in_dim=data.x.size(1),
        hidden_dim=mc.get("hidden_dim", 128),
        out_dim=data.num_classes,
        num_relations=data.num_relations,
        num_time_steps=data.num_time_steps,
        rel_dim=mc.get("rel_dim", 32),
        time_dim=mc.get("time_dim", 32),
        num_layers=mc.get("num_layers", 2),
        dropout=mc.get("dropout", 0.3),
        aggr=mc.get("aggr", "mean"),
        time_encoding=mc.get("time_encoding", "absolute"),
        attn_heads=mc.get("attn_heads", 4),
        use_relation=mc.get("use_relation", True),
        use_time=mc.get("use_time", True),
    )


def build_trainer_from_cfg(
    cfg: dict[str, Any],
    model,
    data,
    results_dir: Path,
    run_name: str,
    device: str,
):
    from src.training.trainer import Trainer

    tc = cfg.get("training", {})
    return Trainer(
        model=model,
        data=data,
        lr=tc.get("lr", 1e-3),
        weight_decay=tc.get("weight_decay", 1e-4),
        epochs=tc.get("epochs", 200),
        patience=tc.get("patience", 20),
        batch_size=tc.get("batch_size", 1024),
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


def load_runs(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def append_run(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_HEADER)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_exists(
    rows: list[dict[str, str]],
    stage: str,
    mode: str,
    intervention_id: str,
    cumulative_label: str,
    config_key: str,
    seed: int,
) -> bool:
    for row in rows:
        if (
            row.get("stage") == stage
            and row.get("mode") == mode
            and row.get("intervention_id") == intervention_id
            and row.get("cumulative_label") == cumulative_label
            and row.get("config_key") == config_key
            and int(row.get("seed", -1)) == seed
            and row.get("status") == "done"
        ):
            return True
    return False


def parse_float(value: str | float | int | None) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def filter_rows(rows: list[dict[str, str]], **filters: Any) -> list[dict[str, str]]:
    out = []
    for row in rows:
        ok = True
        for key, expected in filters.items():
            if expected is None:
                continue
            if str(row.get(key)) != str(expected):
                ok = False
                break
        if ok and row.get("status") == "done":
            out.append(row)
    return out


def mean_metric(rows: list[dict[str, str]], metric: str) -> float:
    vals = [parse_float(r.get(metric)) for r in rows]
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return math.nan
    return float(sum(vals) / len(vals))


def rows_by_seed_metric(rows: list[dict[str, str]], metric: str) -> dict[int, float]:
    out: dict[int, list[float]] = {}
    for row in rows:
        seed = int(row["seed"])
        out.setdefault(seed, []).append(parse_float(row.get(metric)))
    return {seed: float(sum(vals) / len(vals)) for seed, vals in out.items() if vals}


def determine_promoted_interventions(manifest: dict[str, Any], rows: list[dict[str, str]]) -> list[str]:
    threshold = float(manifest["decision_policy"]["screen_promote_min_delta"])
    baseline_rows = filter_rows(rows, stage="screen", mode="baseline", config_key="official")
    baseline_ap = mean_metric(baseline_rows, "ap")
    promoted: list[str] = []
    for intervention_id in manifest["interventions"]:
        int_rows = filter_rows(
            rows,
            stage="screen",
            mode="independent",
            intervention_id=intervention_id,
            config_key="official",
        )
        int_ap = mean_metric(int_rows, "ap")
        if math.isnan(int_ap) or math.isnan(baseline_ap):
            continue
        if int_ap - baseline_ap >= threshold:
            promoted.append(intervention_id)
    return promoted


def evaluate_confirm_decisions(
    manifest: dict[str, Any],
    rows: list[dict[str, str]],
) -> dict[str, dict[str, Any]]:
    decision_cfg = manifest["decision_policy"]
    promoted = determine_promoted_interventions(manifest, rows)

    baseline_off = filter_rows(rows, stage="confirm", mode="baseline", config_key="official")
    baseline_tmp = filter_rows(rows, stage="confirm", mode="baseline", config_key="temporal")
    baseline_off_ap = mean_metric(baseline_off, "ap")
    baseline_tmp_ap = mean_metric(baseline_tmp, "ap")
    baseline_off_r100 = mean_metric(baseline_off, "recall@100")
    baseline_seed_ap = rows_by_seed_metric(baseline_off, "ap")

    decisions: dict[str, dict[str, Any]] = {}
    for intervention_id in promoted:
        off_rows = filter_rows(
            rows,
            stage="confirm",
            mode="independent",
            intervention_id=intervention_id,
            config_key="official",
        )
        tmp_rows = filter_rows(
            rows,
            stage="confirm",
            mode="independent",
            intervention_id=intervention_id,
            config_key="temporal",
        )
        off_ap = mean_metric(off_rows, "ap")
        tmp_ap = mean_metric(tmp_rows, "ap")
        off_r100 = mean_metric(off_rows, "recall@100")
        off_seed_ap = rows_by_seed_metric(off_rows, "ap")

        wins = 0
        for seed, b_ap in baseline_seed_ap.items():
            if seed in off_seed_ap and off_seed_ap[seed] > b_ap:
                wins += 1

        off_delta = off_ap - baseline_off_ap if not (math.isnan(off_ap) or math.isnan(baseline_off_ap)) else math.nan
        tmp_delta = tmp_ap - baseline_tmp_ap if not (math.isnan(tmp_ap) or math.isnan(baseline_tmp_ap)) else math.nan
        r100_delta = (
            off_r100 - baseline_off_r100
            if not (math.isnan(off_r100) or math.isnan(baseline_off_r100))
            else math.nan
        )

        keep = (
            not math.isnan(off_delta)
            and not math.isnan(tmp_delta)
            and off_delta >= float(decision_cfg["confirm_min_official_delta"])
            and wins >= int(decision_cfg["confirm_min_seed_wins"])
            and tmp_delta >= float(decision_cfg["confirm_min_temporal_delta"])
        )

        decisions[intervention_id] = {
            "keep": keep,
            "official_ap_delta": off_delta,
            "temporal_ap_delta": tmp_delta,
            "official_recall100_delta": r100_delta,
            "official_seed_wins": wins,
            "official_mean_ap": off_ap,
            "temporal_mean_ap": tmp_ap,
        }

    return decisions


def rank_kept_interventions(decisions: dict[str, dict[str, Any]]) -> list[str]:
    kept_ids = [iid for iid, d in decisions.items() if d.get("keep")]
    kept_ids.sort(
        key=lambda iid: (
            parse_float(decisions[iid].get("official_ap_delta")),
            parse_float(decisions[iid].get("official_recall100_delta")),
        ),
        reverse=True,
    )
    return kept_ids


def should_accept_increment(
    current_official_ap: float,
    current_temporal_ap: float,
    trial_official_ap: float,
    trial_temporal_ap: float,
    min_incremental_official_delta: float,
    min_incremental_temporal_delta: float,
) -> tuple[bool, float, float]:
    inc_off = (
        trial_official_ap - current_official_ap
        if not (math.isnan(trial_official_ap) or math.isnan(current_official_ap))
        else math.nan
    )
    inc_tmp = (
        trial_temporal_ap - current_temporal_ap
        if not (math.isnan(trial_temporal_ap) or math.isnan(current_temporal_ap))
        else math.nan
    )
    accept = (
        not math.isnan(inc_off)
        and not math.isnan(inc_tmp)
        and inc_off >= min_incremental_official_delta
        and inc_tmp >= min_incremental_temporal_delta
    )
    return accept, inc_off, inc_tmp


def run_one(
    *,
    manifest: dict[str, Any],
    runs_csv: Path,
    base_cfg_path: str,
    config_key: str,
    cfg_variant: dict[str, Any],
    stage: str,
    mode: str,
    intervention_id: str,
    cumulative_label: str,
    seed: int,
    resume: bool,
    device: str,
) -> None:
    rows = load_runs(runs_csv)
    if resume and run_exists(rows, stage, mode, intervention_id, cumulative_label, config_key, seed):
        logger.info(
            f"Skipping existing run: stage={stage} mode={mode} intervention={intervention_id} "
            f"config={config_key} seed={seed}"
        )
        return

    run_id = _sanitize_label(
        f"{stage}_{mode}_{intervention_id}_{cumulative_label}_{config_key}_seed{seed}"
    )
    cfg_hash = _config_hash(cfg_variant)
    results_root = Path(manifest["execution"]["results_root"])
    artifacts_dir = results_root / "artifacts" / config_key
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    row = {
        "study_name": manifest["study_name"],
        "stage": stage,
        "mode": mode,
        "intervention_id": intervention_id,
        "cumulative_label": cumulative_label,
        "config_key": config_key,
        "config_path": str(base_cfg_path),
        "seed": seed,
        "run_id": run_id,
        "status": "error",
        "result_path": "",
        "config_hash": cfg_hash,
        "auroc": "",
        "ap": "",
        "f1": "",
        "recall@100": "",
        "recall@1000": "",
        "error": "",
    }

    try:
        set_seed(seed)
        data = load_data_from_cfg(cfg_variant)
        model = build_trgnn_from_cfg(cfg_variant, data)
        trainer = build_trainer_from_cfg(
            cfg_variant,
            model,
            data,
            artifacts_dir,
            run_name=run_id,
            device=device,
        )
        results = trainer.train()
        result_path = trainer.save_results(results, run_id)
        trainer.close()

        tm = results.get("test_metrics", {})
        row.update(
            {
                "status": "done",
                "result_path": str(result_path),
                "auroc": tm.get("auroc", ""),
                "ap": tm.get("ap", ""),
                "f1": tm.get("f1", ""),
                "recall@100": tm.get("recall@100", ""),
                "recall@1000": tm.get("recall@1000", ""),
            }
        )
        logger.info(
            f"Completed {run_id}: AP={row['ap']} AUROC={row['auroc']} "
            f"R@100={row['recall@100']}"
        )
    except Exception as exc:  # pragma: no cover - defensive logging
        row["error"] = str(exc)
        logger.exception(f"Run failed: {run_id}")
    finally:
        append_run(runs_csv, row)


def run_baselines(manifest: dict[str, Any], runs_csv: Path, resume: bool, device: str) -> None:
    base_cfgs = manifest["base_configs"]
    for stage, seeds in [("screen", manifest["seeds_screen"]), ("confirm", manifest["seeds_confirm"])]:
        for config_key, cfg_path in base_cfgs.items():
            base_cfg = load_yaml(cfg_path)
            for seed in seeds:
                run_one(
                    manifest=manifest,
                    runs_csv=runs_csv,
                    base_cfg_path=cfg_path,
                    config_key=config_key,
                    cfg_variant=base_cfg,
                    stage=stage,
                    mode="baseline",
                    intervention_id="baseline",
                    cumulative_label="baseline",
                    seed=int(seed),
                    resume=resume,
                    device=device,
                )


def run_independent_stage(
    manifest: dict[str, Any],
    runs_csv: Path,
    stage: str,
    intervention_ids: list[str],
    seeds: list[int],
    resume: bool,
    device: str,
) -> None:
    base_cfgs = manifest["base_configs"]
    interventions = manifest["interventions"]
    for intervention_id in intervention_ids:
        spec = interventions[intervention_id]
        for config_key, cfg_path in base_cfgs.items():
            base_cfg = load_yaml(cfg_path)
            variant_cfg = apply_intervention(base_cfg, spec)
            if not oat_guard(base_cfg, variant_cfg, spec.get("patch", {})):
                raise ValueError(f"OAT guard failed for intervention '{intervention_id}' on config '{config_key}'.")
            for seed in seeds:
                run_one(
                    manifest=manifest,
                    runs_csv=runs_csv,
                    base_cfg_path=cfg_path,
                    config_key=config_key,
                    cfg_variant=variant_cfg,
                    stage=stage,
                    mode="independent",
                    intervention_id=intervention_id,
                    cumulative_label=intervention_id,
                    seed=int(seed),
                    resume=resume,
                    device=device,
                )


def combine_intervention_patches(manifest: dict[str, Any], intervention_ids: list[str]) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    for intervention_id in intervention_ids:
        patch = deep_merge(patch, manifest["interventions"][intervention_id].get("patch", {}))
    return patch


def _baseline_mean_for_config(rows: list[dict[str, str]], config_key: str) -> float:
    return mean_metric(filter_rows(rows, stage="confirm", mode="baseline", config_key=config_key), "ap")


def _cumulative_mean_for_label(rows: list[dict[str, str]], config_key: str, label: str) -> float:
    return mean_metric(
        filter_rows(
            rows,
            stage="confirm",
            mode="cumulative",
            config_key=config_key,
            cumulative_label=label,
        ),
        "ap",
    )


def run_cumulative_stage(manifest: dict[str, Any], runs_csv: Path, resume: bool, device: str) -> None:
    rows = load_runs(runs_csv)
    decisions = evaluate_confirm_decisions(manifest, rows)
    kept_ids = rank_kept_interventions(decisions)

    logger.info(f"Cumulative stage candidates (kept from confirm): {kept_ids}")
    base_cfgs = manifest["base_configs"]
    seeds_confirm = [int(s) for s in manifest["seeds_confirm"]]
    min_off = float(manifest["cumulative_policy"]["min_incremental_official_delta"])
    min_tmp = float(manifest["cumulative_policy"]["min_incremental_temporal_delta"])

    accepted: list[str] = []
    current_label = "baseline"
    path_rows: list[dict[str, Any]] = []

    for candidate in kept_ids:
        trial_ids = accepted + [candidate]
        trial_label = "+".join(trial_ids)
        trial_patch = combine_intervention_patches(manifest, trial_ids)

        for config_key, cfg_path in base_cfgs.items():
            base_cfg = load_yaml(cfg_path)
            trial_cfg = deep_merge(base_cfg, trial_patch)
            for seed in seeds_confirm:
                run_one(
                    manifest=manifest,
                    runs_csv=runs_csv,
                    base_cfg_path=cfg_path,
                    config_key=config_key,
                    cfg_variant=trial_cfg,
                    stage="confirm",
                    mode="cumulative",
                    intervention_id=candidate,
                    cumulative_label=trial_label,
                    seed=seed,
                    resume=resume,
                    device=device,
                )

        rows = load_runs(runs_csv)
        if current_label == "baseline":
            current_off = _baseline_mean_for_config(rows, "official")
            current_tmp = _baseline_mean_for_config(rows, "temporal")
        else:
            current_off = _cumulative_mean_for_label(rows, "official", current_label)
            current_tmp = _cumulative_mean_for_label(rows, "temporal", current_label)

        trial_off = _cumulative_mean_for_label(rows, "official", trial_label)
        trial_tmp = _cumulative_mean_for_label(rows, "temporal", trial_label)
        accept, inc_off, inc_tmp = should_accept_increment(
            current_official_ap=current_off,
            current_temporal_ap=current_tmp,
            trial_official_ap=trial_off,
            trial_temporal_ap=trial_tmp,
            min_incremental_official_delta=min_off,
            min_incremental_temporal_delta=min_tmp,
        )
        if accept:
            accepted.append(candidate)
            current_label = trial_label

        path_rows.append(
            {
                "step": len(path_rows) + 1,
                "candidate": candidate,
                "trial_label": trial_label,
                "accepted": accept,
                "inc_official_ap": inc_off,
                "inc_temporal_ap": inc_tmp,
                "current_label_after_step": current_label,
            }
        )

    results_root = Path(manifest["execution"]["results_root"])
    path_file = results_root / "cumulative_path.csv"
    path_file.parent.mkdir(parents=True, exist_ok=True)
    with open(path_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "candidate",
                "trial_label",
                "accepted",
                "inc_official_ap",
                "inc_temporal_ap",
                "current_label_after_step",
            ],
        )
        writer.writeheader()
        for row in path_rows:
            writer.writerow(row)

    logger.info(f"Cumulative path saved to {path_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OAT intervention study for TR-GNN.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="configs/studies/dgraphfin_oat.yaml",
        help="Path to study YAML manifest.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["baseline", "screen", "confirm", "cumulative", "all"],
        default="all",
        help="Which stage to run.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resume behavior and rerun entries even if they exist.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device target (default: auto)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = str(resolve_device(args.device))
    manifest = load_manifest(args.manifest)
    resume = bool(manifest["execution"].get("resume", True)) and not args.no_resume
    results_root = Path(manifest["execution"]["results_root"])
    results_root.mkdir(parents=True, exist_ok=True)
    runs_csv = results_root / "runs.csv"

    if args.stage in {"baseline", "all"}:
        run_baselines(manifest, runs_csv, resume=resume, device=device)

    if args.stage in {"screen", "all"}:
        run_independent_stage(
            manifest,
            runs_csv,
            stage="screen",
            intervention_ids=list(manifest["interventions"].keys()),
            seeds=[int(s) for s in manifest["seeds_screen"]],
            resume=resume,
            device=device,
        )

    if args.stage in {"confirm", "all"}:
        rows = load_runs(runs_csv)
        promoted = determine_promoted_interventions(manifest, rows)
        logger.info(f"Promoted interventions: {promoted}")
        run_independent_stage(
            manifest,
            runs_csv,
            stage="confirm",
            intervention_ids=promoted,
            seeds=[int(s) for s in manifest["seeds_confirm"]],
            resume=resume,
            device=device,
        )

    if args.stage in {"cumulative", "all"}:
        run_cumulative_stage(manifest, runs_csv, resume=resume, device=device)


if __name__ == "__main__":
    main()
