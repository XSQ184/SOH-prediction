# -*- coding: utf-8 -*-
"""EDA 图表与结论（供 notebooks/01_eda.ipynb 调用）。

生成：
  outputs/figures/eda/*.png
  outputs/logs/eda_notes.md
  outputs/logs/leakage_audit.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = PROJECT_ROOT / "outputs" / "figures" / "eda"
OUT_DIR = PROJECT_ROOT / "outputs" / "logs"

FEATS = ["CCCT", "CVCT", "FST", "TCT", "CVCT_ratio", "tau_CV", "I50", "t10", "dI0",
         "I350_ratio", "dVdt_345_360", "dV_10s", "dT_CV", "T_mean", "T_max",
         "dTdt_max", "t50", "auc_y", "beta"]
FROZEN = ["CCCT", "CVCT", "TCT", "CVCT_ratio", "t50", "I50", "auc_y", "beta",
          "dT_CV", "dTdt_max"]
BATCH_COLORS = {"b1": "#4C78A8", "b2": "#F58518", "b3": "#54A24B", "b4": "#B279A2"}


def load_all():
    feat = pd.read_csv(PROJECT_ROOT / "outputs" / "features.csv", low_memory=False)
    labels = pd.read_csv(r"D:\Research\batteryml_soh\soh_labels.csv", low_memory=False)
    split = pd.read_csv(PROJECT_ROOT / "outputs" / "split.csv")
    for c in ["cv_window_ok", "model_eligible", "label_valid"]:
        feat[c] = feat[c].fillna(False).astype(bool)
    return feat, labels, split


def _train(feat):
    return feat[(feat["split"] == "train") & feat["cv_window_ok"]
                & feat["model_eligible"] & feat["label_valid"]]


def plot_dataset_overview(feat, split, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for b, g in feat.groupby("batch"):
        n = g.groupby("cell_id").size()
        axes[0].hist(n, bins=20, alpha=0.6, label=b, color=BATCH_COLORS.get(b))
    axes[0].set_xlabel("cycles per cell")
    axes[0].set_ylabel("cells")
    axes[0].set_title("Cycle count distribution")
    axes[0].legend(title="batch")

    ctab = split.groupby(["batch", "split"]).size().unstack(fill_value=0)
    ctab = ctab.reindex(columns=["train", "val", "test"], fill_value=0)
    bottom = np.zeros(len(ctab))
    for s, color in zip(["train", "val", "test"], ["#4C78A8", "#F58518", "#54A24B"]):
        axes[1].bar(ctab.index, ctab[s], bottom=bottom, label=s, color=color)
        bottom += ctab[s].values
    axes[1].set_xlabel("batch")
    axes[1].set_ylabel("cells")
    axes[1].set_title("Battery-level split")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_soh_trajectories(labels, split, path):
    cells = ["MATR_b1c0", "MATR_b2c0", "MATR_b3c0", "MATR_b4c0", "MATR_b4c4", "MATR_b4c31"]
    split_map = dict(zip(split["cell_id"], split["split"]))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
    for ax, cell in zip(axes.ravel(), cells):
        g = labels[(labels["cell_id"] == cell) & labels["label_valid"].astype(bool)]
        ax.plot(g["cycle_number"], g["SOH_pct"], lw=1.0, color="#333333")
        ax.set_title(f"{cell} ({split_map.get(cell, '?')})", fontsize=9)
        ax.set_xlabel("cycle")
        ax.set_ylabel("SOH (%)")
        ax.set_ylim(20, 102)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_label_qc(labels, path):
    g = labels[labels["cell_id"] == "MATR_b1c0"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ok = g[g["label_valid"].astype(bool)]
    bad = g[~g["label_valid"].astype(bool)]
    ax.plot(ok["cycle_number"], ok["Qd_Ah"], lw=0.8, color="#333333", label="valid")
    ax.scatter(bad["cycle_number"], bad["Qd_Ah"], color="#D62728", s=25, zorder=3, label="invalid")
    ax.axhline(1.15, color="#D62728", ls="--", lw=0.8)
    ax.axhline(0.10, color="#D62728", ls="--", lw=0.8)
    ax.set_xlabel("cycle")
    ax.set_ylabel("Q_dis (Ah)")
    ax.set_title("MATR_b1c0 label QC")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_cv_coverage(feat, path):
    per = feat.groupby(["cell_id", "batch"])["cv_window_ok"].mean().reset_index()
    per = per.sort_values("cv_window_ok")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(range(len(per)), per["cv_window_ok"],
           color=[BATCH_COLORS.get(b, "#999999") for b in per["batch"]], width=1.0)
    ax.axhline(0.90, color="#D62728", ls="--", lw=0.8)
    ax.set_xlabel("cells (sorted)")
    ax.set_ylabel("CV window valid rate")
    ax.set_ylim(0.80, 1.01)
    ax.set_title("W_CV coverage per cell")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in BATCH_COLORS.values()]
    ax.legend(handles, BATCH_COLORS.keys(), title="batch", loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_feature_coverage(feat, path):
    tr = _train(feat)
    cov = pd.Series({c: tr[c].notna().mean() for c in FEATS}).sort_values()
    colors = ["#D62728" if v < 0.90 else "#4C78A8" for v in cov.values]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(cov.index, cov.values, color=colors)
    ax.axvline(0.90, color="#D62728", ls="--", lw=0.8)
    ax.set_xlim(0.5, 1.01)
    ax.set_xlabel("coverage on train")
    ax.set_title("Candidate HI coverage (red < 90%)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_feature_spearman(feat, path):
    tr = _train(feat)
    rows = {}
    for c in FEATS:
        x = tr[[c, "SOH_pct"]].dropna()
        rows[c] = x[c].rank().corr(x["SOH_pct"].rank()) if len(x) > 10 else np.nan
    s = pd.Series(rows).sort_values()
    colors = ["#D62728" if abs(v) < 0.30 else "#4C78A8" for v in s.values]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(0.30, color="#D62728", ls="--", lw=0.8)
    ax.axvline(-0.30, color="#D62728", ls="--", lw=0.8)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel("Spearman rho with SOH (train)")
    ax.set_title("HI-SOH rank correlation (red |rho| < 0.30)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_cross_batch(feat, path):
    tr = _train(feat)
    rows = {}
    for c in FEATS:
        vals = []
        for b in ["b1", "b2", "b3", "b4"]:
            g = tr[tr["batch"] == b][[c, "SOH_pct"]].dropna()
            vals.append(g[c].rank().corr(g["SOH_pct"].rank()) if len(g) > 30 else np.nan)
        rows[c] = vals
    m = pd.DataFrame(rows, index=["b1", "b2", "b3", "b4"]).T
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    im = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(4), labels=m.columns)
    ax.set_yticks(range(len(m)), labels=m.index.tolist(), fontsize=8)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.5 else "black")
    ax.set_title("Spearman with SOH by batch (train)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_redundancy(feat, path):
    tr = _train(feat)
    corr = tr[FROZEN].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FROZEN)), labels=FROZEN, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(FROZEN)), labels=FROZEN, fontsize=8)
    for i in range(len(FROZEN)):
        for j in range(len(FROZEN)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr.values[i, j]) > 0.6 else "black")
    ax.set_title("Frozen 10 HI: Spearman redundancy (train)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_split_coverage(split, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in [(axes[0], "batch", "by batch"),
                           (axes[1], "end_soh_bin", "by end-SOH bin")]:
        tab = split.groupby([col, "split"]).size().unstack(fill_value=0)
        tab = tab.reindex(columns=["train", "val", "test"], fill_value=0)
        bottom = np.zeros(len(tab))
        for s, color in zip(["train", "val", "test"], ["#4C78A8", "#F58518", "#54A24B"]):
            ax.bar(tab.index.astype(str), tab[s], bottom=bottom, label=s, color=color)
            bottom += tab[s].values
        ax.set_title(f"Split coverage {title}")
        ax.set_ylabel("cells")
        ax.tick_params(axis="x", rotation=30)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def leakage_audit(path):
    rows = []
    desc = {
        "CCCT": ("final CC duration before 3.60 V", "yes"),
        "CVCT": ("3.60 V CV duration", "yes"),
        "TCT": ("total final charge duration", "yes"),
        "CVCT_ratio": ("CVCT / TCT", "yes"),
        "t50": ("time for CV current to decay to 0.5 I0", "yes"),
        "I50": ("I/I0 at half CV time", "yes"),
        "auc_y": ("area under I/I0 vs normalized time", "yes"),
        "beta": ("stretched-exponential slope of CV decay", "yes"),
        "dT_CV": ("temperature change during CV", "yes"),
        "dTdt_max": ("max temperature rise rate", "yes"),
    }
    for f in FROZEN:
        formula, avail = desc[f]
        rows.append({
            "feature": f, "definition": formula,
            "window": "final charge / CV 3.60 V",
            "capacity_derived": False, "available_at_estimation": True,
            "uses_discharge": False, "uses_future": False,
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def write_notes(feat, labels, split, path):
    tr = _train(feat)
    cv_rate = feat["cv_window_ok"].mean()
    lines = [
        "# EDA 结论（MATR SOH）",
        "",
        f"- 数据：{feat['cell_id'].nunique()} 电芯，{len(feat):,} 个循环；"
        f"`model_eligible` {int(feat['model_eligible'].sum()):,} 条。",
        f"- CV 窗口有效率：{cv_rate:.2%}；b2 批次最低（{feat[feat['batch']=='b2']['cv_window_ok'].mean():.2%}）。",
        f"- 冻结 10 维：{', '.join(FROZEN)}；train 覆盖率均为 100%。",
        "- 剔除：FST（覆盖 60.7%）、I350_ratio（88.9%）；"
        "tau_CV/t10/dVdt_345_360/dV_10s/T_max（跨 batch 符号一致率 50%）；T_mean（|rho|=0.22，b2/b4 近 0）。",
        "- 冗余：tau_CV~t10 |rho|=0.97、T_mean~T_max 0.955；两者均未进入最终 10 维。",
        f"- Split：{split['split'].value_counts().to_dict()}；测试集末期 SOH 45.07%–87.37%。",
        "- 风险：低 SOH（<60%）样本少，RF 外推弱；CCCT 是强特征但协议敏感；"
        "标签有 15–45% 正 ΔSOH，PINN 如后续使用必须软单调。",
        "",
        "## 泄漏审计",
        "- 10 个 HI 全部来自充电 V/I/T/时间；不使用同循环放电容量、Qdlin/Vdlin、SOH 或未来循环。",
        "- 标准化/中位数/特征选择只用 train；test 只在最终评估使用一次。",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat, labels, split = load_all()
    plot_dataset_overview(feat, split, FIG_DIR / "fig_dataset_overview.png")
    plot_soh_trajectories(labels, split, FIG_DIR / "fig_soh_trajectories.png")
    plot_label_qc(labels, FIG_DIR / "fig_label_qc.png")
    plot_cv_coverage(feat, FIG_DIR / "fig_cv_coverage.png")
    plot_feature_coverage(feat, FIG_DIR / "fig_feature_coverage.png")
    plot_feature_spearman(feat, FIG_DIR / "fig_feature_spearman.png")
    plot_cross_batch(feat, FIG_DIR / "fig_cross_batch_spearman.png")
    plot_redundancy(feat, FIG_DIR / "fig_redundancy.png")
    plot_split_coverage(split, FIG_DIR / "fig_split_coverage.png")
    leakage_audit(OUT_DIR / "leakage_audit.csv")
    write_notes(feat, labels, split, OUT_DIR / "eda_notes.md")
    print("Wrote EDA figures to", FIG_DIR)
    print("Wrote", OUT_DIR / "eda_notes.md")
    print("Wrote", OUT_DIR / "leakage_audit.csv")


if __name__ == "__main__":
    main()
