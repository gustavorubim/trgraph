from pathlib import Path

from scripts.summarize_study import _generate_plots


def test_generate_study_plots(tmp_path):
    figure_dir = tmp_path / "plots"
    rows = [
        {"stage": "screen", "mode": "baseline", "config_key": "official", "status": "done", "ap": "0.0400"},
        {"stage": "screen", "mode": "independent", "intervention_id": "I00", "config_key": "official", "status": "done", "ap": "0.0412"},
        {"stage": "screen", "mode": "independent", "intervention_id": "I01", "config_key": "official", "status": "done", "ap": "0.0390"},
    ]
    decisions = {
        "I00": {
            "keep": True,
            "official_ap_delta": 0.0012,
            "temporal_ap_delta": 0.0002,
            "official_recall100_delta": 0.0003,
        },
        "I01": {
            "keep": False,
            "official_ap_delta": -0.0010,
            "temporal_ap_delta": -0.0008,
            "official_recall100_delta": -0.0004,
        },
    }
    cumulative_rows = [
        {"step": "1", "candidate": "I00", "inc_official_ap": "0.0012", "inc_temporal_ap": "0.0002"},
        {"step": "2", "candidate": "I01", "inc_official_ap": "-0.0003", "inc_temporal_ap": "-0.0006"},
    ]
    interventions = ["I00", "I01"]

    outputs = _generate_plots(
        figure_dir=figure_dir,
        rows=rows,
        decisions=decisions,
        cumulative_rows=cumulative_rows,
        interventions=interventions,
    )

    assert len(outputs) == 5
    for path in outputs:
        assert Path(path).exists()
