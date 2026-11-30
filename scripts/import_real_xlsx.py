"""Import real-arm recordings (Yaskawa, axes L = joint 1, U = joint 2) from the lab workbook
into the dataset format (signals/, truth/, manifest.csv).

  python -m scripts.import_real_xlsx --xlsx "Lần đo thật – Yaskawa L U.xlsx" --data data/real --prefix Y

Workbook sheets (by position): 0 = one row per run, 1 = samples (degrees, torque in % of
rated or N·m), 2 = parameters (rated torque of axes L and U in N·m).
Run ids are renamed <prefix>NNNN so they never collide with runs already in the folder;
existing manifest rows with the same new ids are replaced.
"""
import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.faults import FaultSchedule
from src.simulator import SIGNAL_COLUMNS, TRUTH_COLUMNS

SEVERITY = {"Lỗi nhẹ": "mild", "Lỗi nặng": "severe", "Lỗi tăng dần": "gradual"}


def parse_run(row, threshold):
    """Manifest fields + FaultSchedule from one row of the run sheet."""
    note = str(row["Ghi chú"])
    if row["Tình trạng"] == "Khỏe":
        scen = "healthy_load" if "đổi tải" in note else "healthy_speed"
        return scen, "healthy", FaultSchedule(label_threshold=threshold)
    desc = str(row["Cách tạo lỗi"])
    joint = int(row.iloc[3])
    mult = float(re.search(r"([\d.]+)\s*×", desc).group(1))
    if "tăng dần" in desc:
        ramp = float(re.search(r"trong\s+([\d.]+)\s*s", desc).group(1))
        fault = FaultSchedule("gradual", joint, float(row.iloc[4]), mult, ramp, threshold)
    elif "tăng bậc" in desc:
        fault = FaultSchedule("abrupt", joint, float(row.iloc[4]), mult, 0.0, threshold)
    else:
        raise ValueError(f"{row.iloc[0]}: unknown fault description {desc!r}")
    sev = next((v for k, v in SEVERITY.items() if note.startswith(k)), None)
    if sev is None:
        raise ValueError(f"{row.iloc[0]}: unknown severity in note {note!r}")
    return f"{sev}_j{joint}", sev, fault


def to_signals(samples, unit, rated, f_out):
    """Degrees -> rad, torque -> N·m, resample to the pipeline rate."""
    t = samples.iloc[:, 1].to_numpy(float)
    dt = np.diff(t)
    if not np.allclose(dt, dt[0], rtol=1e-3):
        raise ValueError("non-uniform time base")
    q = np.deg2rad(samples.iloc[:, [2, 3, 4, 5]].to_numpy(float))  # q1, q2 meas; q1, q2 des
    tau = samples.iloc[:, [6, 7]].to_numpy(float)
    if unit == "% định mức":
        tau = tau * np.asarray(rated) / 100.0
    elif unit != "N·m":
        raise ValueError(f"unsupported torque unit {unit!r} (needs a torque constant)")
    qd = np.gradient(q, t, axis=0)  # the workbook has no velocity columns
    # shortcut: linear interpolation 10 Hz -> f_sample adds no information; record at 100 Hz when possible.
    t_new = np.round(np.arange(t[0], t[-1] + 1e-9, 1.0 / f_out), 6)
    interp = lambda y: np.column_stack([np.interp(t_new, t, y[:, i]) for i in range(y.shape[1])])
    q, qd, tau = interp(q), interp(qd), interp(tau)
    return pd.DataFrame({
        "t": t_new, "q1_meas": q[:, 0], "q2_meas": q[:, 1], "qd1_meas": qd[:, 0], "qd2_meas": qd[:, 1],
        "q1_des": q[:, 2], "q2_des": q[:, 3], "qd1_des": qd[:, 2], "qd2_des": qd[:, 3],
        "tau1_req": tau[:, 0], "tau2_req": tau[:, 1], "tau1_applied": tau[:, 0], "tau2_applied": tau[:, 1],
    })[SIGNAL_COLUMNS]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--prefix", default="Y")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    f_out = cfg["timing"]["f_sample"]
    thr = cfg["fault"]["label_threshold_multiplier"]

    sheets = pd.read_excel(a.xlsx, sheet_name=None)
    runs, samples, params = list(sheets.values())[:3]
    runs = runs.dropna(subset=[runs.columns[0]])
    rated = params.set_index(params.columns[0]).iloc[:, 0]
    rated = [float(rated[[k for k in rated.index if "trục L" in k][0]]),
             float(rated[[k for k in rated.index if "trục U" in k][0]])]

    out = Path(a.data)
    (out / "signals").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in runs.reset_index(drop=True).iterrows():
        src_id = r.iloc[0]
        run_id = f"{a.prefix}{i + 1:04d}"
        scen, sev, fault = parse_run(r, thr)
        sig = to_signals(samples[samples.iloc[:, 0] == src_id], r["Đơn vị mô-men"], rated, f_out)
        m = np.array([fault.multipliers(t) for t in sig["t"]])
        truth = pd.DataFrame({"t": sig["t"], "q1_true": np.nan, "q2_true": np.nan, "qd1_true": np.nan,
                              "qd2_true": np.nan, "fric_mult1": m[:, 0], "fric_mult2": m[:, 1],
                              "label": [fault.label(t) for t in sig["t"]]})[TRUTH_COLUMNS]
        sig.to_csv(out / "signals" / f"{run_id}.csv.gz", index=False, float_format="%.10g")
        truth.to_csv(out / "truth" / f"{run_id}.csv.gz", index=False, float_format="%.10g")
        declared = re.search(r"biết\s+([\d.]+)\s*kg", str(r["Ghi chú"]))
        rows.append({
            "run_id": run_id, "group_id": f"{a.prefix}G{i + 1:03d}", "subset": "indomain", "scenario": scen,
            "fault_kind": fault.kind, "severity": sev, "fault_joint": fault.joint,
            "duration": float(sig["t"].iloc[-1]), "payload": r["Tải (kg)"],
            "payload_declared": float(declared.group(1)) if declared else np.nan,
            "traj_kind": "real", "t_onset": fault.t_onset, "mult_final": fault.mult_final, "ramp": fault.ramp,
            "t_label": fault.t_label, "source_run": src_id, "source_file": Path(a.xlsx).name,
        })

    new = pd.DataFrame(rows)
    mpath = out / "manifest.csv"
    if mpath.exists():
        old = pd.read_csv(mpath)
        new = pd.concat([old[~old["run_id"].isin(new["run_id"])], new], ignore_index=True)
    new.to_csv(mpath, index=False)
    print(f"imported {len(rows)} runs into {out} ({rows[0]['run_id']}..{rows[-1]['run_id']})")
    print(pd.DataFrame(rows).groupby("scenario").size().to_string())


if __name__ == "__main__":
    main()
