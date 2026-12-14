"""Recover the per-run stress3 results of the physics rule and the error-threshold baseline.

  python -m scripts.rescore_stress3

scripts.residual_experiment saved only the totals of these two detectors. This regenerates stress3 from its
recorded config and seed and applies the already frozen detectors. Nothing is trained or tuned, and nothing
is written unless the regenerated runs reproduce the published results:
  * the manifest equals data/stress3/manifest.csv
  * the saved residual Random Forest gives the same per-run table as runs_stress3_residual.csv
  * both detectors give the same totals as results/residual/metrics.json
Outputs: results/residual/runs_stress3_physics_rule.csv and runs_stress3_baseline.csv
"""
import json
import math
import tempfile

import joblib
import pandas as pd

from scripts import build_features, build_residual_features
from scripts.residual_experiment import rule_scores
from src.config import PROJECT_ROOT
from src.dataset import generate_dataset, load_manifest
from src.training import baseline_scores, evaluate_detector, load_feature_table, rf_scores

RESULTS = PROJECT_ROOT / "results" / "residual"


def check_same(new, old, where):
    if isinstance(old, dict):
        assert new.keys() == old.keys(), where
        for k in old:
            check_same(new[k], old[k], f"{where}.{k}")
    else:
        assert (math.isnan(new) and math.isnan(old)) or math.isclose(new, old, rel_tol=1e-9, abs_tol=1e-9), \
            f"{where}: regenerated {new}, published {old}"


def main():
    published = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    base = json.loads((PROJECT_ROOT / "models" / "standard" / "baseline.json").read_text(encoding="utf-8"))
    info = json.loads((PROJECT_ROOT / "data" / "stress3" / "generation_info.json").read_text(encoding="utf-8"))
    rf = joblib.load(PROJECT_ROOT / "models" / "residual_residual" / "model_bundle.joblib")
    with tempfile.TemporaryDirectory() as tmp:
        data, _, _ = generate_dataset("stress3", "standard", info["config"], data_root=tmp, subsets=["stress"])
        manifest = load_manifest(data)
        pd.testing.assert_frame_equal(manifest, load_manifest(PROJECT_ROOT / "data" / "stress3"), rtol=1e-12)
        build_features.main(["--data", str(data)])
        build_residual_features.main(["--data", str(data)])
        tables = {w: load_feature_table(data, w) for w in info["config"]["features"]["window_s_options"]}

    def score(window_s, scores, threshold, n_on, n_off):
        d = tables[window_s]
        _, runs, s = evaluate_detector(d, scores(d), threshold, int(n_on), n_off, manifest, rf["stride_s"])
        return runs, s

    runs, _ = score(rf["window_s"], lambda d: rf_scores(rf["model"], d, rf["feature_names"]),
                    rf["threshold"], rf["n_on"], rf["n_off"])
    old = pd.read_csv(RESULTS / "runs_stress3_residual.csv", keep_default_na=False, na_values=[""])
    runs["detect_type"] = runs["detect_type"].replace("", float("nan"))
    pd.testing.assert_frame_equal(runs, old, check_dtype=False, rtol=1e-9)

    rule = published["physics_rule"]
    op = rule["operating_point"]
    results = {
        "physics_rule": score(rule["window_s"], rule_scores, op["threshold"], op["n_on"], rf["n_off"]),
        "baseline": score(base["window_s"], lambda d: baseline_scores(base, d), base["threshold"], base["n_on"],
                          base["n_off"]),
    }
    for det, (_, s) in results.items():
        check_same(s, published[det]["stress3"], det)
    for det, (runs, _) in results.items():
        runs.to_csv(RESULTS / f"runs_stress3_{det}.csv", index=False)
        print(f"{det}: matches metrics.json, saved {len(runs)} runs")


if __name__ == "__main__":
    main()
