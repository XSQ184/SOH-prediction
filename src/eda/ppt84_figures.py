# -*- coding: utf-8 -*-
"""PPT 第 84 页四张图：真实 vs 预测、SOH-cycle、残差、逐电芯误差。

设计约束（dataviz skill）：
  - 分类色只用蓝/橙两槽：Ridge #257de0，RF #f47230；文字用墨色，不用系列色。
  - 白底、细网格、无上/右框；直接标注关键值；两张图内不放双 y 轴。
  - 输出 300 dpi PNG + 矢量 PDF，供报告/PPT 使用。

Usage:
    python src/eda/ppt84_figures.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "ppt84"
TEST_CSV = PROJECT_ROOT / "outputs" / "baseline" / "predictions_test.csv"

# dataviz reference palette (light)
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
HIGHLIGHT = "#dc3c3d"


def _style():
    plt.rcParams.update({
        "font.family": "Microsoft YaHei",
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "legend.frameon": False,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 300,
    })


def _metrics(y, p):
    e = p - y
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
        "bias": float(np.mean(e)),
    }


def _save(fig, stem):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote", OUT_DIR / f"{stem}.png")


def fig_true_vs_pred(df):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0), sharex=True, sharey=True)
    for ax, col, name, color in [
        (axes[0], "pred_ridge", "Ridge（线性）", BLUE),
        (axes[1], "pred_rf", "Random Forest（非线性）", ORANGE),
    ]:
        y = df["SOH_pct"].to_numpy()
        p = df[col].to_numpy()
        ax.scatter(y, p, s=4, alpha=0.14, color=color, linewidths=0, rasterized=True)
        lo, hi = 40, 100
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.0, ls="--", zorder=3)
        m = _metrics(y, p)
        ax.text(0.04, 0.96,
                f"MAE = {m['MAE']:.3f} pp\nRMSE = {m['RMSE']:.3f} pp\nR² = {m['R2']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=0.8))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(name, color=INK, pad=8)
        ax.set_xlabel("真实 SOH (%)")
        ax.grid(alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("预测 SOH (%)")
    fig.suptitle("测试集真实 SOH 与预测 SOH", x=0.02, ha="left", fontsize=13, color=INK)
    fig.text(0.02, 0.005, "Test split: 36 unseen cells / 29,602 cycles; dashed line y = x.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _save(fig, "fig84_true_vs_pred")


def fig_soh_cycle(df):
    per = df.groupby("cell_id").apply(
        lambda g: pd.Series({
            "mae_rf": np.mean(np.abs(g["pred_rf"] - g["SOH_pct"])),
            "mae_ridge": np.mean(np.abs(g["pred_ridge"] - g["SOH_pct"])),
            "soh_min": g["SOH_pct"].min(),
            "batch": str(g.name).split("_")[1][:2],
        }), include_groups=False
    ).sort_values("mae_rf", ascending=False)
    cells = list(per.index[:3])
    # 再加最低 SOH 电芯 + 两个不同 batch 的代表
    cells.append(per["soh_min"].idxmin())
    for b in ["b2", "b3"]:
        cand = [c for c in per.index if per.loc[c, "batch"] == b and c not in cells]
        if cand:
            cells.append(cand[len(cand) // 2])
    cells = list(dict.fromkeys(cells))[:6]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharex=False, sharey=False)
    for ax, cell in zip(axes.ravel(), cells):
        g = df[df["cell_id"] == cell].sort_values("cycle_number")
        ax.plot(g["cycle_number"], g["SOH_pct"], color=INK, lw=1.6, label="真实")
        ax.plot(g["cycle_number"], g["pred_rf"], color=ORANGE, lw=1.1, label="RF 预测")
        m = per.loc[cell]
        ax.set_title(f"{cell}（{m['batch']}）  MAE_RF={m['mae_rf']:.2f} pp", fontsize=9.5, color=INK)
        ax.set_xlabel("循环")
        ax.set_ylabel("SOH (%)")
        ax.grid(alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [
        Line2D([0], [0], color=INK, lw=1.6, label="真实"),
        Line2D([0], [0], color=ORANGE, lw=1.1, label="RF 预测"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, fontsize=9)
    fig.suptitle("测试电芯 SOH 退化轨迹：真实 vs RF 预测", x=0.02, ha="left", fontsize=13, color=INK)
    fig.text(0.02, 0.005, "Test split: 36 unseen cells; panels selected by worst RF MAE and SOH coverage. "
                          "Ridge trajectory omitted for readability (see per-cell error figure).",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    _save(fig, "fig84_soh_cycle")


def fig_residuals(df):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=False)
    bins = np.linspace(-10, 10, 81)
    for ax, col, name, color in [
        (axes[0], "pred_ridge", "Ridge", BLUE),
        (axes[1], "pred_rf", "Random Forest", ORANGE),
    ]:
        e = (df[col] - df["SOH_pct"]).to_numpy()
        ax.hist(e, bins=bins, density=True, color=color, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(0, color=INK2, lw=1.0, ls="--")
        ax.axvline(np.mean(e), color=INK, lw=1.0)
        ax.text(0.97, 0.95,
                f"mean = {np.mean(e):+.3f} pp\nMAE = {np.mean(np.abs(e)):.3f} pp\n"
                f"P(|e|>2) = {np.mean(np.abs(e) > 2):.2%}",
                transform=ax.transAxes, va="top", ha="right", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=0.8))
        ax.set_title(name, color=INK, pad=8)
        ax.set_xlabel("残差（预测 − 真实，pp）")
        ax.set_ylabel("密度")
        ax.set_xlim(-10, 10)
        ax.grid(alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("测试集残差分布", x=0.02, ha="left", fontsize=13, color=INK)
    fig.text(0.02, 0.005, "Dashed line: zero; solid line: mean residual; x-axis clipped to ±10 pp.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    _save(fig, "fig84_residuals")


def fig_per_cell(df):
    per = df.groupby("cell_id").apply(
        lambda g: pd.Series({
            "mae_rf": np.mean(np.abs(g["pred_rf"] - g["SOH_pct"])),
            "mae_ridge": np.mean(np.abs(g["pred_ridge"] - g["SOH_pct"])),
        }), include_groups=False
    ).sort_values("mae_rf", ascending=True)  # barh 从下往上
    labels = [f"{c}（{c.split('_')[1][:2]}）" for c in per.index]
    y = np.arange(len(per))
    fig, ax = plt.subplots(figsize=(8.6, 9.2))
    # dumbbell: 灰线连接 Ridge/RF，蓝/橙点表示两模型
    for yi, (_, row) in zip(y, per.iterrows()):
        ax.plot([row["mae_ridge"], row["mae_rf"]], [yi, yi], color=GRID, lw=2.0, zorder=1)
    ax.scatter(per["mae_ridge"], y, s=34, color=BLUE, zorder=3, label="Ridge")
    ax.scatter(per["mae_rf"], y, s=34, color=ORANGE, zorder=3, label="Random Forest")
    ax.axvline(per["mae_rf"].mean(), color=INK2, lw=1.0, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("逐电芯 MAE (pp)")
    ax.set_title("测试集逐电芯误差", loc="left", fontsize=13, color=INK, pad=10)
    ax.grid(axis="x", alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=9)
    # 标注最差 3 个电芯的 RF MAE
    for yi in y[-3:]:
        row = per.iloc[yi]
        ax.text(row["mae_rf"] + 0.08, yi, f"{row['mae_rf']:.2f}", va="center",
                fontsize=7.5, color=INK)
    overall_mae = float(np.mean(np.abs(df["pred_rf"] - df["SOH_pct"])))
    fig.text(0.02, 0.005,
             f"Rows sorted by RF MAE; dashed line = mean per-cell MAE (MAE_macro) = "
             f"{per['mae_rf'].mean():.3f} pp; sample-weighted MAE = {overall_mae:.3f} pp; "
             "test split 36 cells.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _save(fig, "fig84_per_cell_error")


def main():
    _style()
    df = pd.read_csv(TEST_CSV)
    fig_true_vs_pred(df)
    fig_soh_cycle(df)
    fig_residuals(df)
    fig_per_cell(df)
    print("All figures written to", OUT_DIR)


if __name__ == "__main__":
    main()
