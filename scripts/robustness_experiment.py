"""Sensitivity checks of the physics-residual detectors (2-joint arm, simulation only).

  python -m scripts.robustness_experiment [--data-root data]

1. Ablation: the same detectors with the payload-error correction removed (delta p = 0),
   at the declared-payload error used in the project (0.1 kg) and at 0.5 and 1.0 kg. stress3 is
   re-simulated with the same seed, so only the declared payload (also seen by the controller) differs.
2. Wrong arm model in the detector: every mass, centre of mass and inertia scaled together
   by -10..+10 %, or each one drawn independently within +/-5 % and +/-10 %.

Post-hoc analysis: stress3 had already been seen. The published operating points stay frozen; rows marked
"recalibrated" re-select threshold and n_on on the validation split (never on test or stress3).
Nothing is written unless the unmodified friction rule and Random Forest reproduce the published stress3 runs.
Output: results/residual/robustness.csv
"""
import argparse
import copy
import os
import tempfile
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # many tiny least-squares fits: run-level parallelism only

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from scripts.bootstrap_ci import run_rows
from scripts.residual_experiment import rule_scores
from src.config import PROJECT_ROOT, load_config
from src.dataset import generate_dataset, load_manifest, load_signals, load_truth
from src.dynamics import RobotParams
from src.features import window_end_indices, window_labels, window_sizes
from src.residual import ACC_HALF_WIDTH, RESIDUAL_FEATURE_NAMES, run_residual_signals, window_residual_features
from src.training import evaluate_detector, rf_scores, select_operating_point

WINDOW_S = 1.0  # window selected for both residual detectors
INERTIAL = ["m1", "m2", "lc1", "lc2", "I1", "I2", "armature1", "armature2"]
N_DRAWS = 20
SEED = 20261216


def run_windows(job):
    """Residual features of one run for a detector arm model `scale` (one factor per INERTIAL entry)."""
    data, run_id, declared, cfg, scale, correct = job
    sig, truth = load_signals(data, run_id), load_truth(data, run_id)
    p = RobotParams.from_config(cfg)
    p = replace(p, **{k: getattr(p, k) * s for k, s in zip(INERTIAL, scale)})
    fs, fc, fr = cfg["timing"]["f_sample"], cfg["features"], cfg["friction"]
    r, y, qd = run_residual_signals(sig, declared, p, fs)
    if not correct:
        y = np.zeros_like(y)  # no payload column: the fitted payload error is 0
    wn, sn = window_sizes(WINDOW_S, fc["stride_s"], fs)
    ends = window_end_indices(r.shape[1], wn, sn, fs, fc["monitor_start_s"])
    X = [window_residual_features(*(a[:, e - wn + 1:e - ACC_HALF_WIDTH + 1] for a in (r, y, qd)),
                                  fr["epsilon"], fr["nominal_b"], fr["nominal_tau_c"]) for e in ends]
    label, mixed = window_labels(truth, ends, wn)
    return pd.DataFrame(X, columns=RESIDUAL_FEATURE_NAMES).assign(
        run_id=run_id, t_end=sig["t"].to_numpy()[ends], label=label, mixed=mixed)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    a = ap.parse_args(argv)
    root, cfg = Path(a.data_root), load_config()
    tc, stride, ones = cfg["training"], cfg["features"]["stride_s"], np.ones(len(INERTIAL))
    results = PROJECT_ROOT / "results" / "residual"
    split = pd.read_csv(root / "standard" / "split_manifest.csv").set_index("run_id")["split"]
    std, s3 = load_manifest(root / "standard"), load_manifest(root / "stress3")
    sets = {p: (root / "standard", std[std["run_id"].map(split) == p]) for p in ("train", "val", "test")}
    sets["stress3"] = (root / "stress3", s3)
    rf = joblib.load(PROJECT_ROOT / "models" / "residual_residual" / "model_bundle.joblib")
    rf["model"].n_jobs = 1
    rf_op = (rf["threshold"], rf["n_on"])
    forest = lambda model: lambda d: rf_scores(model, d, RESIDUAL_FEATURE_NAMES)
    rule_grid = list(np.round(np.arange(1.1, 2.55, 0.1), 2))
    rows = []

    with Pool() as pool, tempfile.TemporaryDirectory() as tmp:
        def table(name, scale=ones, correct=True):
            data, man = sets[name]
            jobs = [(data, r.run_id, float(r.payload_declared), cfg, scale, correct) for r in man.itertuples()]
            return pd.concat(pool.imap(run_windows, jobs), ignore_index=True)

        def calibrate(d, scores, grid):
            op, _ = select_operating_point(d, scores(d), grid, tc["n_on_grid"], tc["n_off"], sets["val"][1],
                                           stride, tc["max_false_alarms_per_min"])
            return op["threshold"], int(op["n_on"])

        def add(experiment, condition, correct, det, op_kind, name, d, scores, op):
            man = sets[name][1]
            _, runs, s = evaluate_detector(d, scores(d), op[0], int(op[1]), tc["n_off"], man, stride)
            ci = {m["metric"]: m for m in run_rows(runs.merge(man[["run_id", "group_id"]], on="run_id"), "group",
                                                   np.random.default_rng(SEED))}
            fa = ci["false_alarms_per_healthy_min"]
            rows.append({"experiment": experiment, "condition": condition, "payload_correction": correct,
                         "detector": det, "operating_point": op_kind, "threshold": op[0], "n_on": int(op[1]),
                         "set": name.split("@")[0], "detected": s["n_detected"], "n_fault": s["n_fault_runs"],
                         "false_alarms": s["false_alarms"], "fa_per_healthy_min": s["false_alarms_per_healthy_min"],
                         "fa_low": fa["ci_low"], "fa_high": fa["ci_high"],
                         "healthy_runs_with_fa": s["healthy_runs_with_false_alarm"], "n_healthy": s["n_healthy_runs"],
                         "delay_median_s": s["delay_median"], "window_f1": s["window_alarm_state"]["f1"]})
            return runs

        # --- unmodified detectors must reproduce the published runs ---
        base = {n: table(n) for n in ("val", "test", "stress3")}
        for det, scores, op, f in (("friction_rule", rule_scores, (1.3, 1), "physics_rule"),
                                   ("random_forest", forest(rf["model"]), rf_op, "residual")):
            new = add("check", "nominal", True, det, "frozen", "stress3", base["stress3"], scores, op)
            old = pd.read_csv(results / f"runs_stress3_{f}.csv")
            for c in ("false_alarms", "detected", "delay"):
                np.testing.assert_allclose(new[c].astype(float), old[c].astype(float), atol=1e-6, err_msg=f"{det} {c}")
        rows.clear()
        print("published stress3 runs reproduced", flush=True)

        # --- 1. payload correction on / off, for growing declared-payload error ---
        for err in (0.5, 1.0):
            c = copy.deepcopy(load_config(None))
            c["controller"]["payload_declared_error"], c["seed"] = err, 20261121
            d, _, failed = generate_dataset(f"e{err}", "standard", c, data_root=tmp, subsets=["stress"])
            assert not failed
            m = load_manifest(d)
            pd.testing.assert_series_equal(m["payload"], s3["payload"], rtol=1e-12)  # same runs as stress3
            sets[f"stress3@{err}"] = (d, m)
        train = table("train", correct=False)
        train = train[~train["mixed"]]
        no_dp = RandomForestClassifier(random_state=cfg["seed"], n_jobs=1, **rf["rf_params"]).fit(
            train[RESIDUAL_FEATURE_NAMES].to_numpy(), train["label"].to_numpy())
        val0 = table("val", correct=False)
        dets = {True: [("friction_rule", "frozen", rule_scores, (1.3, 1)),
                       ("random_forest", "frozen", forest(rf["model"]), rf_op)],
                False: [("friction_rule", "frozen", rule_scores, (1.3, 1)),
                        ("friction_rule", "recalibrated", rule_scores, calibrate(val0, rule_scores, rule_grid)),
                        ("random_forest", "retrained", forest(no_dp),
                         calibrate(val0, forest(no_dp), tc["threshold_grid"]))]}
        for correct in (True, False):
            for name in ("test", "stress3", "stress3@0.5", "stress3@1.0"):
                d = table(name, correct=correct)
                err = name.split("@")[1] if "@" in name else "0.1"
                for det, kind, scores, op in dets[correct]:
                    add("payload", f"declared error <= {err} kg", correct, det, kind, name, d, scores, op)
        print("payload ablation done", flush=True)

        # --- 2. wrong arm model in the detector ---
        rng = np.random.default_rng(SEED)
        conditions = [(f"all {x:+.0%}", ones * (1 + x)) for x in (-0.1, -0.05, 0.0, 0.05, 0.1)]
        conditions += [(f"random +/-{e:.0%} #{i}", 1 + rng.uniform(-e, e, len(INERTIAL)))
                       for e in (0.05, 0.1) for i in range(N_DRAWS)]
        for label, scale in conditions:
            for correct in (True, False) if label.startswith("all") else (True,):
                val = table("val", scale, correct)
                op = calibrate(val, rule_scores, rule_grid)
                for name in ("test", "stress3"):
                    d = table(name, scale, correct)
                    add("model", label, correct, "friction_rule", "frozen", name, d, rule_scores, (1.3, 1))
                    add("model", label, correct, "friction_rule", "recalibrated", name, d, rule_scores, op)
                    if correct:
                        add("model", label, correct, "random_forest", "frozen", name, d, forest(rf["model"]), rf_op)
            print(label, flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(results / "robustness.csv", index=False, float_format="%.4f")
    print(f"saved {results / 'robustness.csv'}: {len(out)} rows")


if __name__ == "__main__":
    main()
