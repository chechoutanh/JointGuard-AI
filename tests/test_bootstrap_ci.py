import json

import numpy as np
import pandas as pd
import pytest

from scripts.bootstrap_ci import RESULTS, SOURCES, resample, run_rows


@pytest.mark.parametrize("source", SOURCES, ids=lambda s: f"{s[1]}-{s[2]}")
def test_estimates_match_published_metrics(source):
    _, name, det, path, _ = source
    folder = RESULTS / path.split("/")[0]
    m = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    part = {"stress3": "stress3", "kuka_test": "test", "kuka_stress": "stress", "yaskawa_test": "test"}[name]
    s = {"residual": lambda: m[det.replace("rf_", "")][part], "kuka": lambda: m[det][part]}.get(
        folder.name, lambda: m[part]["rf"])()
    runs = pd.read_csv(RESULTS / path)
    got = {r["metric"]: r for r in run_rows(runs, "run", np.random.default_rng(0))}
    assert got["detection_rate"]["estimate"] == pytest.approx(s["detection_rate"])
    assert got["false_alarms_per_healthy_min"]["estimate"] == pytest.approx(s["false_alarms_per_healthy_min"])
    assert got["healthy_runs_with_false_alarm"]["count"] == s["healthy_runs_with_false_alarm"]
    assert got["delay_median_s"]["estimate"] == pytest.approx(s["delay_median"])
    for r in got.values():
        assert r["ci_low"] <= r["estimate"] <= r["ci_high"]


def test_median_of_replicates_ignores_missed_runs():
    runs = pd.DataFrame({"run_id": list("abcd"), "is_fault_run": [True, True, True, False],
                         "detected": [True, True, False, False], "delay": [1.0, 3.0, np.nan, np.nan],
                         "false_alarms": 0, "healthy_minutes": 1.0})
    r = run_rows(runs, "run", np.random.default_rng(0))[3]
    assert (r["ci_low"], r["estimate"], r["ci_high"]) == (1.0, 2.0, 3.0)
    assert r["n_boot_valid"] == pytest.approx(10_000 * (1 - 1 / 27), rel=0.01)  # all three draws missed


def test_groups_are_drawn_whole():
    idx = resample(np.array(["x", "y", "x", "y"]), np.random.default_rng(0))
    assert {tuple(p) for p in idx[:, :2]} == {(0, 2), (1, 3)}
