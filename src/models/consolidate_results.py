# -*- coding: utf-8 -*-
"""合并 val/test 预测与指标，生成第 87 页要求的 predictions.csv / metrics.csv。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\SOH")
BASE = ROOT / "outputs" / "baseline"
OUT = ROOT / "outputs"


def _metrics(df: pd.DataFrame, pred_col: str) -> pd.Series:
    y = df["SOH_pct"].to_numpy()
    p = df[pred_col].to_numpy()
    e = p - y
    return pd.Series({
        "n": len(df),
        "MAE_pp": np.mean(np.abs(e)),
        "RMSE_pp": np.sqrt(np.mean(e ** 2)),
        "R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2) if len(y) > 1 else np.nan,
        "bias_pp": np.mean(e),
    })


def main():
    val = pd.read_csv(BASE / "predictions_val_final.csv")
    test = pd.read_csv(BASE / "predictions_test.csv")
    pred = pd.concat([val, test], ignore_index=True)
    pred["batch"] = pred["cell_id"].str.extract(r"MATR_(b\d)")[0]
    pred = pred.sort_values(["split", "cell_id", "cycle_number"]).reset_index(drop=True)
    pred.to_csv(OUT / "predictions.csv", index=False)
    print("Wrote", OUT / "predictions.csv", pred.shape)

    # 主指标表（val/test，Ridge/RF per-seed/ensemble）
    metrics = pd.read_csv(BASE / "metrics_final.csv")
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print("Wrote", OUT / "metrics.csv", metrics.shape)

    # 逐电芯
    rows = []
    for split, g in pred.groupby("split"):
        for model, col in [("ridge", "pred_ridge"), ("rf", "pred_rf")]:
            for cell, cg in g.groupby("cell_id"):
                m = _metrics(cg, col)
                rows.append({"split": split, "model": model, "cell_id": cell,
                             "batch": cg["batch"].iloc[0], **m.to_dict()})
    per_cell = pd.DataFrame(rows)
    per_cell.to_csv(OUT / "metrics_per_cell.csv", index=False)
    print("Wrote", OUT / "metrics_per_cell.csv", per_cell.shape)

    # 分 SOH 区间
    bins = [0, 60, 75, 80, 85, 90, 95, 101]
    labels = ["<60", "60-75", "75-80", "80-85", "85-90", "90-95", "95-100"]
    rows = []
    for split, g in pred.groupby("split"):
        g = g.copy()
        g["soh_bin"] = pd.cut(g["SOH_pct"], bins=bins, right=False, labels=labels)
        for model, col in [("ridge", "pred_ridge"), ("rf", "pred_rf")]:
            for b, bg in g.groupby("soh_bin", observed=True):
                m = _metrics(bg, col)
                rows.append({"split": split, "model": model, "soh_bin": str(b), **m.to_dict()})
    by_bin = pd.DataFrame(rows)
    by_bin.to_csv(OUT / "metrics_by_soh_bin.csv", index=False)
    print("Wrote", OUT / "metrics_by_soh_bin.csv", by_bin.shape)

    # 分 batch
    rows = []
    for split, g in pred.groupby("split"):
        for model, col in [("ridge", "pred_ridge"), ("rf", "pred_rf")]:
            for b, bg in g.groupby("batch"):
                m = _metrics(bg, col)
                rows.append({"split": split, "model": model, "batch": b, **m.to_dict()})
    by_batch = pd.DataFrame(rows)
    by_batch.to_csv(OUT / "metrics_by_batch.csv", index=False)
    print("Wrote", OUT / "metrics_by_batch.csv", by_batch.shape)

    print("\ntest RF overall:")
    print(metrics[(metrics.split == "test") & (metrics.model == "rf_ensemble")].to_string(index=False))


if __name__ == "__main__":
    main()
