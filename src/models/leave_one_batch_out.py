# -*- coding: utf-8 -*-
"""Leave-one-batch-out 泛化诊断（可选，对应 PPT85 第④问的加强版）。

固定主实验选出的 Ridge alpha / RF 参数，每次留一个 batch 做 test，
其余 batch 全部做 train；用于和 BatteryBench 的 MATR batch-4 结果做粗略对照。

Usage:
    python src/models/leave_one_batch_out.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import build_matrices, load_config, metrics_block  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "features.yaml"))
    ap.add_argument("--features", default=str(PROJECT_ROOT / "outputs" / "features.csv"))
    ap.add_argument("--summary", default=str(PROJECT_ROOT / "outputs" / "baseline" / "baseline_summary.json"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "baseline" / "leave_one_batch_out.csv"))
    ap.add_argument("--rf-seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=300)
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    ridge_alpha = float(summary["ridge"]["best_alpha"])
    rf_params = summary["rf"]["best_params"]

    df = pd.read_csv(args.features, low_memory=False)
    for c in ["cv_window_ok", "model_eligible", "label_valid"]:
        df[c] = df[c].fillna(False).astype(bool)
    df = df[df["cv_window_ok"] & df["model_eligible"] & df["label_valid"]].copy()

    rows = []
    for batch in ["b1", "b2", "b3", "b4"]:
        tr = df[df["batch"] != batch]
        te = df[df["batch"] == batch]
        Xtr, ytr, Xte, yte = build_matrices(tr, te, None, cfg)

        ridge = Ridge(alpha=ridge_alpha).fit(Xtr, ytr)
        p_ridge = ridge.predict(Xte)
        rows.append({"held_out_batch": batch, "model": "ridge", **metrics_block(yte, p_ridge, te["cell_id"])})

        rf = RandomForestRegressor(
            n_estimators=args.n_estimators, random_state=args.rf_seed, n_jobs=-1, **rf_params
        ).fit(Xtr, ytr)
        p_rf = rf.predict(Xte)
        rows.append({"held_out_batch": batch, "model": "rf", **metrics_block(yte, p_rf, te["cell_id"])})
        print(batch, "done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
