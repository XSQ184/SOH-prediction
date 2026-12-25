# -*- coding: utf-8 -*-
"""慢时间尺度（跨循环）特征：由当前及过去循环的 HI 轨迹构造。

只使用当前/过去循环的 HI，不使用 SOH 标签、不使用未来循环。
这些特征是“补充优化”的双时序慢分支候选；主实验仍以 10 个瞬时 HI 为准。

构造 6 个基础 HI 的：
  - mean5   最近 5 个循环（含当前）均值
  - std5    最近 5 个循环（含当前）标准差
  - delta5  当前值 - 前 5 个循环（不含当前）均值
  - slope10 最近 10 个循环（含当前）线性斜率（每循环）

Usage:
    python src/features/history_features.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_FEATURES = ["CCCT", "CVCT", "TCT", "t50", "auc_y", "beta"]
KEY_COLS = ["cell_id", "batch", "cycle_number", "cycle_index", "split",
            "SOH_pct", "cv_window_ok", "model_eligible", "label_valid"]


def _slope(y: np.ndarray) -> float:
    """窗口内最小二乘斜率；至少 5 个有效点。"""
    y = np.asarray(y, dtype=float)
    m = np.isfinite(y)
    if m.sum() < 5:
        return float("nan")
    x = np.arange(len(y), dtype=float)[m]
    yy = y[m]
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return float("nan")
    return float(np.dot(x, yy - yy.mean()) / denom)


def add_history_features(df: pd.DataFrame, base: list[str]) -> pd.DataFrame:
    df = df.sort_values(["cell_id", "cycle_number"]).copy()
    g = df.groupby("cell_id", sort=False)

    for f in base:
        if f not in df.columns:
            continue
        s = df[f]
        # 含当前循环的滚动统计
        df[f"{f}_mean5"] = g[f].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
        df[f"{f}_std5"] = g[f].transform(
            lambda x: x.rolling(5, min_periods=2).std()
        )
        # 不含当前循环的“前 5 轮”均值，用于 delta
        prev_mean = g[f].transform(
            lambda x: x.shift(1).rolling(5, min_periods=1).mean()
        )
        df[f"{f}_delta5"] = s - prev_mean
        # 含当前循环的 10 轮斜率
        df[f"{f}_slope10"] = g[f].transform(
            lambda x: x.rolling(10, min_periods=5).apply(_slope, raw=True)
        )

    # 历史是否可用：至少已有 3 个前序循环
    df["history_available"] = g.cumcount().ge(3).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(PROJECT_ROOT / "outputs" / "features.csv"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "features_history.csv"))
    ap.add_argument("--summary-out",
                    default=str(PROJECT_ROOT / "outputs" / "logs" / "history_features_summary.json"))
    args = ap.parse_args()

    df = pd.read_csv(args.features, low_memory=False)
    hist_cols = [c for c in KEY_COLS if c in df.columns]
    base = [c for c in BASE_FEATURES if c in df.columns]
    out = add_history_features(df[hist_cols + base].copy(), base)

    slow_cols = [c for c in out.columns if c.endswith(("_mean5", "_std5", "_delta5", "_slope10"))]
    out = out.sort_values(["cell_id", "cycle_number"]).reset_index(drop=True)
    out.to_csv(args.out, index=False, float_format="%.6g")
    print(f"Wrote {args.out}  rows={len(out)}  slow_features={len(slow_cols)}")

    usable = out[out["cv_window_ok"].fillna(False).astype(bool)]
    summary = {
        "n_rows": int(len(out)),
        "n_cells": int(out["cell_id"].nunique()),
        "base_features": base,
        "slow_features": slow_cols,
        "history_available": int(out["history_available"].sum()),
        "coverage": {
            c: {"nonnull": int(usable[c].notna().sum()),
                "frac": round(float(usable[c].notna().mean()), 4)}
            for c in slow_cols
        },
    }
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Wrote", args.summary_out)


if __name__ == "__main__":
    main()
