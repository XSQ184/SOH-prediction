# -*- coding: utf-8 -*-
"""用已冻结的超参数做最终 val/test 评估（test 只评一次）。

从 outputs/baseline/baseline_summary.json 读取 Ridge alpha 与 RF 最优参数，
在 train 上重训，在 val/test 上评估；不重新做超参数搜索。

Usage:
    python src/models/final_eval.py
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
from baseline import build_matrices, load_config, load_splits, metrics_block  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "features.yaml"))
    ap.add_argument("--features", default=str(PROJECT_ROOT / "outputs" / "features.csv"))
    ap.add_argument("--summary", default=str(PROJECT_ROOT / "outputs" / "baseline" / "baseline_summary.json"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs" / "baseline"))
    ap.add_argument("--eval-test", action="store_true",
                    help="确认特征/超参数冻结后再打开；test 只评一次")
    ap.add_argument("--n-estimators", type=int, default=None,
                    help="默认优先读 summary 的 rf.n_estimators；否则 300")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    with open(args.summary, "r", encoding="utf-8") as f:
        summary = json.load(f)
    ridge_alpha = float(summary["ridge"]["best_alpha"])
    rf_params = summary["rf"]["best_params"]
    n_estimators = args.n_estimators or int(summary["rf"].get("n_estimators", 300))
    seeds = [int(m["seed"]) for m in summary["rf"]["per_seed"]]
    print("Ridge alpha:", ridge_alpha)
    print("RF params:", rf_params, "seeds:", seeds)

    train, val, test = load_splits(Path(args.features), cfg)
    Xtr, ytr, Xva, yva, Xte, yte = build_matrices(train, val, test, cfg)

    ridge = Ridge(alpha=ridge_alpha).fit(Xtr, ytr)
    pred_va_ridge = ridge.predict(Xva)
    rows = [{"model": "ridge", "split": "val", "seed": "deterministic",
             **metrics_block(yva, pred_va_ridge, val["cell_id"])}]

    rf_preds_va = []
    for seed in seeds:
        model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=seed, n_jobs=-1, **rf_params
        ).fit(Xtr, ytr)
        p = model.predict(Xva)
        rf_preds_va.append(p)
        rows.append({"model": "rf", "split": "val", "seed": seed,
                     **metrics_block(yva, p, val["cell_id"])})
    rf_va = np.mean(rf_preds_va, axis=0)
    rows.append({"model": "rf_ensemble", "split": "val", "seed": "avg",
                 **metrics_block(yva, rf_va, val["cell_id"])})

    pd.DataFrame({
        "cell_id": val["cell_id"].to_numpy(),
        "cycle_number": val["cycle_number"].to_numpy(),
        "cycle_index": val["cycle_index"].to_numpy(),
        "split": "val", "SOH_pct": yva,
        "pred_ridge": pred_va_ridge, "pred_rf": rf_va,
    }).to_csv(Path(args.out_dir) / "predictions_val_final.csv", index=False)

    if args.eval_test:
        pred_te_ridge = ridge.predict(Xte)
        rows.append({"model": "ridge", "split": "test", "seed": "deterministic",
                     **metrics_block(yte, pred_te_ridge, test["cell_id"])})
        rf_preds_te = []
        for seed in seeds:
            model = RandomForestRegressor(
                n_estimators=n_estimators, random_state=seed, n_jobs=-1, **rf_params
            ).fit(Xtr, ytr)
            p = model.predict(Xte)
            rf_preds_te.append(p)
            rows.append({"model": "rf", "split": "test", "seed": seed,
                         **metrics_block(yte, p, test["cell_id"])})
        rf_te = np.mean(rf_preds_te, axis=0)
        rows.append({"model": "rf_ensemble", "split": "test", "seed": "avg",
                     **metrics_block(yte, rf_te, test["cell_id"])})
        pd.DataFrame({
            "cell_id": test["cell_id"].to_numpy(),
            "cycle_number": test["cycle_number"].to_numpy(),
            "cycle_index": test["cycle_index"].to_numpy(),
            "split": "test", "SOH_pct": yte,
            "pred_ridge": pred_te_ridge, "pred_rf": rf_te,
        }).to_csv(Path(args.out_dir) / "predictions_test.csv", index=False)

    out = pd.DataFrame(rows)
    out.to_csv(Path(args.out_dir) / "metrics_final.csv", index=False)
    print(out.to_string(index=False))
    with open(Path(args.out_dir) / "metrics_final.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("Wrote", Path(args.out_dir) / "metrics_final.csv")


if __name__ == "__main__":
    main()
