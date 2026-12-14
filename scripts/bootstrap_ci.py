"""Bootstrap 95% confidence intervals for Tables 1-3 of the paper.

  python -m scripts.bootstrap_ci

Statistics only, on the per-run results saved in results/: nothing is retrained.
The stress3 physics-rule and baseline files come from scripts.rescore_stress3.
Faulty and healthy runs are resampled separately, so every replicate keeps the designed run counts.
  unit = run    every run is drawn independently
  unit = group  whole experiment groups are drawn (simulated and KUKA runs come in pairs sharing a group_id)
The delay median uses detected runs only; replicates with no detection are dropped.
When every run (or no run) is a success the bootstrap interval has zero width, so the exact
(Clopper-Pearson) interval over runs is given in exact_low / exact_high.
Output: results/bootstrap_ci.csv
"""
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT

N_BOOT = 10_000
SEED = 20261214
RESULTS = PROJECT_ROOT / "results"
COLUMNS = ["table", "set", "detector", "unit", "metric", "count", "n", "estimate", "ci_low", "ci_high",
           "exact_low", "exact_high", "n_boot_valid"]
# table, set, detector, per-run results, manifest holding group_id
SOURCES = [
    (1, "stress3", "rf_residual", "residual/runs_stress3_residual.csv", "stress3"),
    (1, "stress3", "rf_original", "residual/runs_stress3_original.csv", "stress3"),
    (1, "stress3", "physics_rule", "residual/runs_stress3_physics_rule.csv", "stress3"),
    (1, "stress3", "baseline", "residual/runs_stress3_baseline.csv", "stress3"),
    (2, "kuka_test", "physics_rule", "kuka/runs_test_physics_rule.csv", "kuka"),
    (2, "kuka_test", "error_baseline", "kuka/runs_test_error_baseline.csv", "kuka"),
    (2, "kuka_stress", "physics_rule", "kuka/runs_stress_physics_rule.csv", "kuka"),
    (2, "kuka_stress", "error_baseline", "kuka/runs_stress_error_baseline.csv", "kuka"),
    (3, "yaskawa_test", "rf_real", "real/runs_test_rf.csv", "real"),
    (3, "yaskawa_test", "rf_sim", "real_transfer/runs_test_rf.csv", "real"),
]


def resample(units, rng):
    """Row indices of N_BOOT replicates, drawing whole units; all units must have the same size."""
    members = np.array([np.flatnonzero(units == u) for u in pd.unique(units)])
    draw = rng.integers(0, len(members), (N_BOOT, len(members)))
    return members[draw].reshape(N_BOOT, -1)


def row(metric, estimate, boot, count=None, n=None):
    boot = boot[~np.isnan(boot)]
    low, high = np.percentile(boot, [2.5, 97.5])
    out = {"metric": metric, "count": count, "n": n, "estimate": estimate, "ci_low": low, "ci_high": high,
           "n_boot_valid": len(boot)}
    if n and count == n:
        out.update(exact_low=0.025 ** (1 / n), exact_high=1.0)
    elif n and count == 0:
        out.update(exact_low=0.0, exact_high=1 - 0.025 ** (1 / n))
    return out


def proportion(metric, success, idx):
    success = np.asarray(success, float)
    return row(metric, success.mean(), success[idx].mean(axis=1), int(success.sum()), len(success))


def run_rows(runs, unit, rng):
    """Intervals for one detector; runs needs the columns of src.evaluation.per_run_events plus group_id."""
    fault = runs[runs["is_fault_run"]].reset_index(drop=True)
    healthy = runs[~runs["is_fault_run"]].reset_index(drop=True)
    i_f, i_h = (resample(d[f"{unit}_id"].to_numpy(), rng) for d in (fault, healthy))

    def total(col):
        return fault[col].to_numpy()[i_f].sum(axis=1) + healthy[col].to_numpy()[i_h].sum(axis=1)

    delay = fault["delay"].to_numpy(float)  # NaN = missed
    boot_delay = np.sort(delay[i_f], axis=1)  # NaN sorts last
    k = (~np.isnan(boot_delay)).sum(axis=1)
    r = np.arange(N_BOOT)
    medians = np.where(k > 0, (boot_delay[r, (k - 1) // 2] + boot_delay[r, k // 2]) / 2, np.nan)
    return [
        proportion("detection_rate", fault["detected"], i_f),
        row("false_alarms_per_healthy_min", runs["false_alarms"].sum() / runs["healthy_minutes"].sum(),
            total("false_alarms") / total("healthy_minutes"), int(runs["false_alarms"].sum())),
        proportion("healthy_runs_with_false_alarm", healthy["false_alarms"] > 0, i_h),
        row("delay_median_s", np.nanmedian(delay), medians, int(fault["detected"].sum())),
    ]


def main():
    rows = []
    for table, name, det, path, data in SOURCES:
        runs = pd.read_csv(RESULTS / path)
        manifest = pd.read_csv(PROJECT_ROOT / "data" / data / "manifest.csv")[["run_id", "group_id"]]
        runs = runs.merge(manifest, on="run_id", how="left", validate="one_to_one")
        for unit in ("run", "group"):
            for m in run_rows(runs, unit, np.random.default_rng(SEED)):
                rows.append({"table": table, "set": name, "detector": det, "unit": unit, **m})
    out = pd.DataFrame(rows, columns=COLUMNS).astype({"count": "Int64", "n": "Int64"})
    out.to_csv(RESULTS / "bootstrap_ci.csv", index=False, float_format="%.4f")
    print(out.drop(columns="table").to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
