import csv
import sys
from pathlib import Path

import pytest
import torch
import yaml

from scripts import run_study
from src.datasets.common import GraphData
from src.datasets.dgraphfin import _bin_timestamps
from src.training.trainer import Trainer
from src.utils.sampling import select_input_nodes
from src.utils.seed import set_seed


class DummyGraphModel(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, uses_graph: bool = True):
        super().__init__()
        self.linear = torch.nn.Linear(in_dim, out_dim)
        self._uses_graph = uses_graph

    def forward(self, x, edge_index=None, edge_type=None, edge_time=None, **kwargs):
        return self.linear(x)

    def get_embeddings(self, x, edge_index=None, edge_type=None, edge_time=None, **kwargs):
        return self.linear(x)

    @property
    def uses_graph(self) -> bool:
        return self._uses_graph


def tiny_graph_data() -> GraphData:
    x = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.1, 0.9],
            [0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    edge_type = torch.zeros(edge_index.size(1), dtype=torch.long)
    edge_time = torch.tensor([1, 3, 5], dtype=torch.long)
    train_mask = torch.tensor([1, 1, 0, 0], dtype=torch.bool)
    val_mask = torch.tensor([0, 1, 0, 0], dtype=torch.bool)
    test_mask = torch.tensor([0, 0, 1, 1], dtype=torch.bool)
    return GraphData(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_time=edge_time,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=2,
        num_relations=1,
        num_time_steps=10,
    )


def test_manifest_validation_requires_keys():
    manifest = {"study_name": "x"}
    with pytest.raises(ValueError):
        run_study.validate_manifest(manifest)


def test_apply_intervention_and_oat_guard():
    base = {"model": {"aggr": "mean"}, "training": {"loss_type": "weighted_ce"}}
    spec = {"patch": {"model": {"aggr": "sum"}}}
    variant = run_study.apply_intervention(base, spec)
    assert variant["model"]["aggr"] == "sum"
    assert variant["training"]["loss_type"] == "weighted_ce"
    assert run_study.oat_guard(base, variant, spec["patch"])

    bad_variant = run_study.deep_merge(variant, {"training": {"loss_type": "focal"}})
    assert not run_study.oat_guard(base, bad_variant, spec["patch"])


def test_decision_policy_and_ranking():
    manifest = {
        "decision_policy": {
            "screen_promote_min_delta": -0.0005,
            "confirm_min_official_delta": 0.001,
            "confirm_min_temporal_delta": -0.0005,
            "confirm_min_seed_wins": 2,
        },
        "interventions": {"I00": {}, "I01": {}},
    }
    rows = [
        # baseline screen / confirm
        {"stage": "screen", "mode": "baseline", "config_key": "official", "status": "done", "ap": "0.0400", "seed": "42"},
        {"stage": "confirm", "mode": "baseline", "config_key": "official", "status": "done", "ap": "0.0400", "recall@100": "0.0030", "seed": "42"},
        {"stage": "confirm", "mode": "baseline", "config_key": "official", "status": "done", "ap": "0.0400", "recall@100": "0.0030", "seed": "123"},
        {"stage": "confirm", "mode": "baseline", "config_key": "official", "status": "done", "ap": "0.0400", "recall@100": "0.0030", "seed": "456"},
        {"stage": "confirm", "mode": "baseline", "config_key": "temporal", "status": "done", "ap": "0.0300", "seed": "42"},
        {"stage": "confirm", "mode": "baseline", "config_key": "temporal", "status": "done", "ap": "0.0300", "seed": "123"},
        {"stage": "confirm", "mode": "baseline", "config_key": "temporal", "status": "done", "ap": "0.0300", "seed": "456"},
        # intervention screen
        {"stage": "screen", "mode": "independent", "intervention_id": "I00", "config_key": "official", "status": "done", "ap": "0.0402", "seed": "42"},
        {"stage": "screen", "mode": "independent", "intervention_id": "I01", "config_key": "official", "status": "done", "ap": "0.0394", "seed": "42"},
        # intervention confirm
        {"stage": "confirm", "mode": "independent", "intervention_id": "I00", "config_key": "official", "status": "done", "ap": "0.0412", "recall@100": "0.0034", "seed": "42"},
        {"stage": "confirm", "mode": "independent", "intervention_id": "I00", "config_key": "official", "status": "done", "ap": "0.0413", "recall@100": "0.0035", "seed": "123"},
        {"stage": "confirm", "mode": "independent", "intervention_id": "I00", "config_key": "official", "status": "done", "ap": "0.0406", "recall@100": "0.0032", "seed": "456"},
        {"stage": "confirm", "mode": "independent", "intervention_id": "I00", "config_key": "temporal", "status": "done", "ap": "0.0298", "seed": "42"},
        {"stage": "confirm", "mode": "independent", "intervention_id": "I00", "config_key": "temporal", "status": "done", "ap": "0.0299", "seed": "123"},
        {"stage": "confirm", "mode": "independent", "intervention_id": "I00", "config_key": "temporal", "status": "done", "ap": "0.0301", "seed": "456"},
    ]
    promoted = run_study.determine_promoted_interventions(manifest, rows)
    assert promoted == ["I00"]

    decisions = run_study.evaluate_confirm_decisions(manifest, rows)
    assert decisions["I00"]["keep"] is True
    ranked = run_study.rank_kept_interventions(decisions)
    assert ranked == ["I00"]


def test_should_accept_increment_logic():
    accept, inc_off, inc_tmp = run_study.should_accept_increment(
        current_official_ap=0.0400,
        current_temporal_ap=0.0300,
        trial_official_ap=0.0408,
        trial_temporal_ap=0.0297,
        min_incremental_official_delta=0.0005,
        min_incremental_temporal_delta=-0.0005,
    )
    assert accept is True
    assert pytest.approx(inc_off, rel=0, abs=1e-8) == 0.0008
    assert pytest.approx(inc_tmp, rel=0, abs=1e-8) == -0.0003


def test_causal_edge_mask_respects_cutoff(tmp_path):
    data = tiny_graph_data()
    model = DummyGraphModel(in_dim=2, uses_graph=True)
    trainer = Trainer(
        model=model,
        data=data,
        epochs=1,
        batch_size=2,
        num_neighbors=[2],
        results_dir=tmp_path / "results",
        eval_mode="causal",
    )
    data_dev = data.to(trainer.device)
    edge_mask = trainer._causal_edge_mask(data_dev, data.val_mask)
    # val node is node 1; latest connected edge-time is 3, so time=5 edge is excluded.
    assert edge_mask.tolist() == [True, True, False]
    trainer.close()


def test_time_binning_uniform_and_quantile():
    raw = torch.tensor([0, 1, 2, 3, 4, 100], dtype=torch.long)
    uniform = _bin_timestamps(raw, num_bins=3, mode="uniform")
    quantile = _bin_timestamps(raw, num_bins=3, mode="quantile")
    assert uniform.min().item() >= 0 and uniform.max().item() <= 2
    assert quantile.min().item() >= 0 and quantile.max().item() <= 2
    # Quantile should separate tail differently than uniform for skewed input.
    assert not torch.equal(uniform, quantile)


def test_balanced_sampler_positive_ratio():
    data = tiny_graph_data()
    mask = torch.tensor([1, 1, 1, 1], dtype=torch.bool)
    selected = select_input_nodes(data, mask, sampler_type="balanced_pos", pos_fraction=0.5)
    y_sel = data.y[selected]
    pos_rate = (y_sel == 1).float().mean().item()
    assert 0.35 <= pos_rate <= 0.65


def test_trainer_reproducible_same_seed(tmp_path):
    data = tiny_graph_data()

    def run_once(seed: int) -> float:
        set_seed(seed)
        model = DummyGraphModel(in_dim=2, uses_graph=False)
        trainer = Trainer(
            model=model,
            data=data,
            epochs=6,
            patience=6,
            results_dir=tmp_path / f"run_{seed}",
            eval_mode="transductive",
        )
        out = trainer.train()
        trainer.close()
        return float(out["test_metrics"]["ap"])

    ap1 = run_once(17)
    ap2 = run_once(17)
    assert ap1 == pytest.approx(ap2, rel=0, abs=1e-8)


def test_run_study_screen_smoke(tmp_path, monkeypatch):
    config_official = tmp_path / "official.yaml"
    config_temporal = tmp_path / "temporal.yaml"
    cfg = {
        "dataset": {"name": "dgraphfin", "data_dir": "unused"},
        "model": {"hidden_dim": 8, "num_layers": 1, "dropout": 0.0},
        "training": {"epochs": 1, "patience": 1, "batch_size": 4, "num_neighbors": [2]},
        "splits": {"type": "official"},
    }
    with open(config_official, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    with open(config_temporal, "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "splits": {"type": "temporal"}}, f)

    manifest = {
        "study_name": "smoke",
        "base_configs": {"official": str(config_official), "temporal": str(config_temporal)},
        "seeds_screen": [42],
        "seeds_confirm": [42, 123, 456],
        "metric_policy": {"primary": "ap", "tie_break": "recall@100"},
        "interventions": {"I00": {"patch": {"model": {"aggr": "sum"}}}},
        "decision_policy": {
            "screen_promote_min_delta": -0.0005,
            "confirm_min_official_delta": 0.001,
            "confirm_min_temporal_delta": -0.0005,
            "confirm_min_seed_wins": 2,
        },
        "cumulative_policy": {
            "min_incremental_official_delta": 0.0005,
            "min_incremental_temporal_delta": -0.0005,
        },
        "execution": {"results_root": str(tmp_path / "results"), "resume": True},
    }
    manifest_path = tmp_path / "manifest.yaml"
    with open(manifest_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f)

    monkeypatch.setattr(run_study, "load_data_from_cfg", lambda cfg_obj: tiny_graph_data())
    monkeypatch.setattr(
        run_study,
        "build_trgnn_from_cfg",
        lambda cfg_obj, data: DummyGraphModel(in_dim=data.x.size(1), uses_graph=False),
    )

    old_argv = sys.argv
    sys.argv = ["run_study.py", "--manifest", str(manifest_path), "--stage", "screen", "--no-resume"]
    try:
        run_study.main()
    finally:
        sys.argv = old_argv

    runs_csv = tmp_path / "results" / "runs.csv"
    assert runs_csv.exists()
    with open(runs_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2  # official + temporal
    assert all(row["status"] == "done" for row in rows)
