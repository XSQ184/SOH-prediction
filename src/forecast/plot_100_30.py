# -*- coding: utf-8 -*-
"""100→30 补充实验图：per-horizon MAE（normal/shift）+ 逐电芯 dual vs persistence。"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:\SOH")
OUT = ROOT / "outputs" / "figures" / "forecast_100_30"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def style():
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
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def load():
    pred = pd.read_csv(ROOT / "outputs" / "forecast_100_30" / "predictions_test_dual.csv")
    feat = pd.read_csv(ROOT / "outputs" / "features.csv", low_memory=False,
                       usecols=["cell_id", "cycle_number", "SOH_pct", "CCCT", "CVCT_ratio"])
    feat = feat.rename(columns={"SOH_pct": "anchor_soh"})
    df = pred.merge(feat, left_on=["cell_id", "anchor_cycle"],
                    right_on=["cell_id", "cycle_number"], how="left", validate="many_to_one")
    df["persist"] = df["anchor_soh"]
    df["err_dual"] = df["SOH_pred"] - df["SOH_true"]
    df["err_persist"] = df["persist"] - df["SOH_true"]
    df["shift"] = (df["CCCT"] < 20) | (df["CVCT_ratio"] > 0.9)
    return df


def plot_horizon(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, name, mask in [(axes[0], "正常协议", ~df["shift"]), (axes[1], "协议切换", df["shift"])]:
        g = df[mask]
        rows = []
        for h, x in g.groupby("horizon"):
            rows.append({"horizon": h,
                         "dual": np.mean(np.abs(x.err_dual)),
                         "persist": np.mean(np.abs(x.err_persist))})
        m = pd.DataFrame(rows)
        ax.plot(m["horizon"], m["dual"], color=BLUE, lw=2.0, marker="o", ms=3, label="双分支模型")
        ax.plot(m["horizon"], m["persist"], color=ORANGE, lw=2.0, marker="s", ms=3, label="Persistence")
        ax.set_title(f"{name}（{g[['cell_id','anchor_cycle']].drop_duplicates().shape[0]} 窗口）",
                     loc="left")
        ax.set_xlabel("预测步长（循环）")
        ax.grid(alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("MAE (pp)")
    fig.suptitle("100→30 预测：分步长 MAE（test）", x=0.02, ha="left", fontsize=13)
    fig.text(0.02, 0.005,
             "Normal = CCCT≥20 s and CVCT_ratio≤0.9; shift = CCCT<20 s or CVCT_ratio>0.9. "
             "Persistence uses the last observed SOH (reference only).",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "fig_100_30_horizon.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_100_30_horizon.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_cells(df):
    per = df.groupby(["cell_id", "shift"]).apply(
        lambda g: pd.Series({
            "dual": np.mean(np.abs(g.err_dual)),
            "persist": np.mean(np.abs(g.err_persist)),
        }), include_groups=False
    ).reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for flag, color, label in [(False, BLUE, "正常协议"), (True, ORANGE, "协议切换")]:
        g = per[per["shift"] == flag]
        ax.scatter(g["persist"], g["dual"], s=38, color=color, label=label,
                   edgecolor="white", linewidth=0.8, zorder=3)
    lo = 0
    hi = max(per["dual"].max(), per["persist"].max()) * 1.08
    ax.plot([lo, hi], [lo, hi], color=INK2, ls="--", lw=1.0)
    for _, r in per.nlargest(3, "dual").iterrows():
        ax.annotate(r["cell_id"], (r["persist"], r["dual"]),
                    xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Persistence 逐电芯 MAE (pp)")
    ax.set_ylabel("双分支模型逐电芯 MAE (pp)")
    ax.set_title("100→30 逐电芯误差（test）", loc="left", fontsize=13)
    ax.grid(alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=9)
    fig.text(0.02, 0.005, "Below the dashed line = dual model better than persistence. "
                          "Test split 36 cells; 2,511 windows.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_100_30_cells.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig_100_30_cells.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    df = load()
    plot_horizon(df)
    plot_cells(df)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
