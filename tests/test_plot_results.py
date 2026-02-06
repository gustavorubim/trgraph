from scripts.plot_results import _pick_ablation_baseline


def test_pick_ablation_baseline_prefers_matching_seed():
    results = {
        "trgnn_seed123": {"test_metrics": {"ap": 0.50}},
        "trgnn_seed42": {"test_metrics": {"ap": 0.60}},
        "ablation_no_time_seed42": {"test_metrics": {"ap": 0.55}},
        "ablation_no_relation_seed42": {"test_metrics": {"ap": 0.53}},
    }

    name, ap, seed = _pick_ablation_baseline(results)

    assert name == "trgnn_seed42"
    assert ap == 0.60
    assert seed == "42"


def test_pick_ablation_baseline_fallback_without_ablation_seed():
    results = {
        "trgnn_seed123": {"test_metrics": {"ap": 0.50}},
        "trgnn_seed42": {"test_metrics": {"ap": 0.60}},
    }

    name, ap, seed = _pick_ablation_baseline(results)

    assert name == "trgnn_seed123"
    assert ap == 0.50
    assert seed is None
