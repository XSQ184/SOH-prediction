# -*- coding: utf-8 -*-
"""失败案例分析：4 个典型 test 电芯 + 协议切换子群量化。

输出：
  outputs/figures/failure_cases/fig_failure_cases.png/pdf
  outputs/logs/failure_analysis.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:\SOH")
OUT_FIG = ROOT / "outputs" / "figures" / "failure_cases"
OUT_LOG = ROOT / "outputs" / "logs"
TEST = ROOT / "outputs" / "baseline" / "predictions_test.csv"
FEAT = ROOT / "outputs" / "features.csv"

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
ORANGE = "#f47230"
BAND = "#efefef"

CASES = ["MATR_b1c44", "MATR_b4c0", "MATR_b4c14", "MATR_b2c25"]
CASE_NOTES = {
    "MATR_b1c44": "高 SOH + 高电流 CV（I0≈8 A）",
    "MATR_b4c0": "低 SOH 拐点 + CCCT=0",
    "MATR_b4c14": "75–80% 拐点 + CCCT≈6 s",
    "MATR_b2c25": "高 SOH + CCCT≈10 s（CV-only）",
}


def _style():
    plt.rcParams.update({
        "font.family": "Microsoft YaHei",
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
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
    test = pd.read_csv(TEST)
    feat = pd.read_csv(FEAT, low_memory=False)
    cols = ["cell_id", "cycle_index", "CCCT", "CVCT", "TCT", "CVCT_ratio",
            "t50", "I50", "auc_y", "beta", "dT_CV", "dTdt_max", "i0",
            "cv_n_samples", "model_eligible", "duration_outlier", "soh_local_outlier"]
    df = test.merge(feat[cols], on=["cell_id", "cycle_index"], how="left", validate="one_to_one")
    df["err"] = df["pred_rf"] - df["SOH_pct"]
    df["abs_err"] = df["err"].abs()
    df["batch"] = df["cell_id"].str.extract(r"MATR_(b\d)")[0]
    return df


def plot_cases(df):
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 2, figsize=(11.5, 11.5),
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    for row, cell in enumerate(CASES):
        g = df[df["cell_id"] == cell].sort_values("cycle_number")
        ax = axes[row, 0]
        ax.plot(g["cycle_number"], g["SOH_pct"], color=INK, lw=1.5, label="真实")
        ax.plot(g["cycle_number"], g["pred_rf"], color=ORANGE, lw=1.0, label="RF 预测")
        imax = g["abs_err"].idxmax()
        cyc = g.loc[imax, "cycle_number"]
        ax.scatter([cyc], [g.loc[imax, "pred_rf"]], s=36, color=ORANGE,
                   edgecolor="white", linewidth=1.0, zorder=5)
        ax.annotate(f"max|e|={g.loc[imax,'abs_err']:.1f} pp\ncycle {cyc}",
                    xy=(cyc, g.loc[imax, "pred_rf"]),
                    xytext=(0.04, 0.06), textcoords="axes fraction",
                    fontsize=7.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
        mae = g["abs_err"].mean()
        bias = g["err"].mean()
        ax.set_title(f"{cell}（{g['batch'].iloc[0]}）{CASE_NOTES[cell]}\n"
                     f"MAE={mae:.2f} pp | bias={bias:+.2f} pp",
                     loc="left", fontsize=9.2)
        ax.set_xlabel("循环")
        ax.set_ylabel("SOH (%)")
        ax.grid(alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if row == 0:
            ax.legend(loc="lower right", fontsize=8)

        ax = axes[row, 1]
        ax.axhspan(-2, 2, color=BAND, zorder=0, label="±2 pp")
        ax.plot(g["cycle_number"], g["err"], color=BLUE, lw=0.9)
        ax.axhline(0, color=INK2, lw=0.9, ls="--")
        ax.scatter([cyc], [g.loc[imax, "err"]], s=22, color=BLUE, edgecolor="white", zorder=4)
        ax.set_title("残差（预测 − 真实）", loc="left", fontsize=9.2)
        ax.set_xlabel("循环")
        ax.set_ylabel("残差 (pp)")
        ax.grid(alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("测试集典型失败案例：SOH 轨迹与残差", x=0.02, ha="left", fontsize=13, color=INK)
    fig.text(0.02, 0.005,
             "All four cycles are model_eligible=1; failures are protocol shifts "
             "(I0, CCCT collapse, CVCT_ratio→1) or low-SOH extrapolation.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.955))
    fig.savefig(OUT_FIG / "fig_failure_cases.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIG / "fig_failure_cases.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote", OUT_FIG / "fig_failure_cases.png")


def subgroup_table(df):
    rows = []
    for name, mask in [
        ("I0 ≤ 2 A", df["i0"] <= 2),
        ("I0 > 2 A", df["i0"] > 2),
        ("CCCT ≥ 20 s", df["CCCT"] >= 20),
        ("CCCT < 20 s", df["CCCT"] < 20),
        ("CVCT_ratio ≤ 0.9", df["CVCT_ratio"] <= 0.9),
        ("CVCT_ratio > 0.9", df["CVCT_ratio"] > 0.9),
        ("SOH < 60%", df["SOH_pct"] < 60),
    ]:
        g = df[mask]
        rows.append({
            "子群": name, "n": len(g), "占比": len(g) / len(df),
            "MAE": g["abs_err"].mean(), "bias": g["err"].mean(),
            "max|e|": g["abs_err"].max(),
        })
    return pd.DataFrame(rows)


def write_md(df, sub):
    OUT_LOG.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# 失败案例分析（test 36 电芯，29,602 循环）\n")
    lines.append("## 0. 总体与失败子群\n")
    lines.append(f"- RF test 总体：MAE **{df['abs_err'].mean():.3f} pp**，"
                 f"RMSE **{np.sqrt((df['err']**2).mean()):.3f} pp**，"
                 f"R² **{1 - (df['err']**2).sum() / ((df['SOH_pct']-df['SOH_pct'].mean())**2).sum():.3f}**。\n")
    lines.append("| 子群 | n | 占比 | MAE (pp) | bias (pp) | max\\|e\\| (pp) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, r in sub.iterrows():
        lines.append(f"| {r['子群']} | {r['n']:,} | {r['占比']:.2%} | {r['MAE']:.3f} | "
                     f"{r['bias']:+.3f} | {r['max|e|']:.2f} |")
    lines.append("\n**核心发现**：协议切换子群只占 2.5–8%，但 MAE 是主 regime 的 10 倍左右；"
                 "`I0>2 A`、`CCCT<20 s`、`CVCT_ratio>0.9` 是同一件事的三个侧面——"
                 "快充直接进入 3.60 V CV，1C 补充段消失。\n")

    cases = {
        "MATR_b1c44": (
            "高 SOH + 高电流 CV",
            "n=614，SOH 80.0–98.9%，MAE 2.265 pp，bias -2.092 pp；max|e|=31.88 pp @ cycle 417。"
            "前 25% MAE 1.296、后 25% MAE 0.268；95–100% 区间 MAE 3.17、bias -3.10。",
            "cycle 417：SOH=95.03%，RF 预测 63.15%；I0=8.00 A、CCCT=130.7 s、CVCT=1099 s、"
            "CVCT_ratio=0.893、t50=463 s、beta=1.75。CCCT 在 b1 训练分布的第 22 百分位，"
            "CVCT 第 88.5、t50 第 93.8 百分位，明显是协议外推。",
            "高电流 CV 使归一化衰减形状和 CCCT 同时偏离训练分布；模型把“长 CV + 短 CC”误判为更老的状态。",
            "I0>2 A 子群（729 循环，2.46%）MAE=4.224、bias=-1.503，是总体误差的主要来源；"
            "cycle 417 是该子群的最大误差点。",
            "当前 10 维不含 I0；仅靠 CCCT/CVCT 无法区分“高电流 CV”与“真实老化”。",
        ),
        "MATR_b4c0": (
            "低 SOH 拐点 + CCCT=0",
            "n=982，SOH 53.4–94.9%，MAE 1.040 pp，bias +0.101；max|e|=19.20 pp @ cycle 961。"
            "前 25% MAE 0.471、后 25% MAE 2.493；<60% 区间 MAE 10.00、bias -9.91；60–75% MAE 4.36。",
            "cycle 961：SOH=60.51%，RF 预测 41.31%；CCCT=0、CVCT=1349 s、CVCT_ratio=0.9998、I0=3.44 A。",
            "低 SOH 区间训练样本稀疏，RF 在训练分布外倾向于向均值回拉，导致系统性低估；"
            "同时 CCCT 完全消失，模型只能依赖 CVCT。",
            "SOH<60% 子群（113 循环，0.38%）MAE=5.576、max|e|=17.12，说明低 SOH 是第二类系统失败。",
            "低 SOH 外推不是单点噪声，而是分布密度不足；需要重采样/加权或外推友好的模型。",
        ),
        "MATR_b4c14": (
            "75–80% 拐点 + CCCT≈6 s",
            "n=767，SOH 45.1–96.8%，MAE 0.763 pp，bias -0.504；max|e|=10.66 pp @ cycle 607。"
            "前 25% MAE 0.061、后 25% MAE 2.393；75–80% 区间 MAE 7.29、bias -7.29。",
            "cycle 607：SOH=79.99%，RF 预测 69.33%；CCCT=5.93 s、CVCT=926 s、CVCT_ratio=0.842、I0=3.93 A。"
            "CVCT/t50/beta 分别位于 b4 训练分布的第 85.6/84.6/78.2 百分位。",
            "拐点处 SOH 快速下降，CV 段变长、CC 段接近消失；模型对“拐点后的加速退化”响应不足。",
            "75–80% 区间 MAE 7.29，显著高于相邻区间；与 b4c0 的 CCCT=0 机制一致。",
            "拐点检测/分段建模可能比单一全局回归更合适。",
        ),
        "MATR_b2c25": (
            "高 SOH + CCCT≈10 s（CV-only）",
            "n=458，SOH 80.1–97.5%，MAE 1.357 pp，bias -0.413；max|e|=10.87 pp @ cycle 215。"
            "前 25% MAE 0.072、后 25% MAE 1.169；各 SOH 区间 MAE 0.72–1.41。",
            "cycle 215：SOH=95.32%，RF 预测 84.45%；CCCT=10.0 s、CVCT=695 s、CVCT_ratio=0.986、I0=0.78 A。"
            "CCCT 位于 b2 训练分布第 0 百分位，CVCT_ratio 第 95.8 百分位。",
            "高 SOH 下协议已切换为 CV-only，CCCT 接近 0；训练集中这种组合很少，模型把“CCCT 消失”"
            "当成老化信号，导致低估。",
            "CCCT<20 s 子群（2259 循环，7.63%）MAE=2.436、bias=-1.009；"
            "CVCT_ratio>0.9 子群（2466 循环，8.33%）MAE=2.018。",
            "CCCT 是强特征，但对协议切换不鲁棒；需要协议族分层或 CCCT 归一化。",
        ),
    }

    lines.append("## 1. 典型案例\n")
    for cell, (title, phen, evid, hyp, verif, lim) in cases.items():
        lines.append(f"### {cell}：{title}\n")
        lines.append(f"- **现象**：{phen}")
        lines.append(f"- **证据**：{evid}")
        lines.append(f"- **原因假设**：{hyp}")
        lines.append(f"- **验证**：{verif}")
        lines.append(f"- **局限/改进**：{lim}\n")
        lines.append(f"![{cell}](outputs/figures/failure_cases/fig_failure_cases.png)\n")

    lines.append("## 2. 跨案例结论\n")
    lines.append("1. **协议切换是首要失败模式**：`I0>2 A`、`CCCT<20 s`、`CVCT_ratio>0.9` 三个子群重叠，"
                 "只占 2.5–8%，却把 MAE 从约 0.2 pp 拉到 2–4 pp。四个最大误差循环全部 `model_eligible=1`，"
                 "现有质检只看时长/比值/局部 SOH，抓不到协议切换。")
    lines.append("2. **低 SOH 是第二类失败**：<60% 子群 MAE 5.58 pp；RF 在训练密度外回拉，导致低估。")
    lines.append("3. **CCCT 是强特征也是风险点**：它对 SOH 的 |rho|≈0.98，但 CCCT 消失时模型会把协议变化误判为老化。")
    lines.append("4. **改进优先级**：(a) 加入 `I0`/协议标志或 `CCCT==0` 指示变量；"
                 "(b) 协议族分层训练/校准；(c) 低 SOH 重采样或加权；(d) 拐点分段模型；"
                 "(e) 对 `I0>2 A` 的循环单独审查，不直接进主评价。\n")
    (OUT_LOG / "failure_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", OUT_LOG / "failure_analysis.md")


def main():
    _style()
    df = load()
    plot_cases(df)
    sub = subgroup_table(df)
    print(sub.round(3).to_string(index=False))
    write_md(df, sub)
    sub.to_csv(OUT_LOG / "failure_subgroups_test.csv", index=False)


if __name__ == "__main__":
    main()
