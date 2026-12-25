# -*- coding: utf-8 -*-
"""PINN-A / PINN 结果图（PLAN §16 口径）。输出 outputs/figures/pinn_analysis。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pinn_analysis"
FIG = ROOT / "outputs" / "figures" / "pinn_analysis"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
})
C = {"RF": "#2E8B57", "PINN-A": "#D97706", "PINN": "#2563EB",
     "CNN": "#7C3AED", "MLP": "#6B7280", "Ridge": "#92400E", "true": "#111111"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def load_preds():
    base = pd.read_csv(ROOT / "outputs" / "features.csv", low_memory=False)
    for c in ["label_valid", "model_eligible", "cv_window_ok"]:
        base = base[base[c].fillna(False).astype(bool)]
    test = base[base.split == "test"].sort_values(["cell_id", "cycle_number"]).reset_index(drop=True)
    train = base[base.split == "train"].copy()
    p = pd.read_csv(ROOT / "outputs" / "predictions.csv")
    p = p[p.split == "test"].sort_values(["cell_id", "cycle_number"])
    t = test.merge(p[["cell_id", "cycle_number", "pred_ridge", "pred_rf"]],
                   on=["cell_id", "cycle_number"], how="left")
    for name, path in {
        "PINN-A": "outputs/pinn_a_cloud/pinn_a_fix/pred_test_A0_seed42.csv",
        "PINN": "outputs/route_b_cloud/pred_test_B1_seed42.csv",
        "CNN": "outputs/route_b_cloud/pred_test_N2_seed42.csv",
        "MLP": "outputs/pinn_a_cloud/pinn_a_fix/pred_test_A5_seed42.csv",
    }.items():
        q = pd.read_csv(ROOT / path)[["cell_id", "cycle_number", "pred_pp"]]
        t[name] = t[["cell_id", "cycle_number"]].merge(q, on=["cell_id", "cycle_number"],
                                                      how="left")["pred_pp"]
    t["switch"] = (t.CCCT < 20) | (t.CVCT_ratio > 0.9) | (t.i0 > 2)
    return t, train


# --------------------------------------------------------------------------- #
# 1. main MAE bars
# --------------------------------------------------------------------------- #
def fig_main():
    s = pd.read_csv(OUT / "main_summary_test.csv")
    order_a = ["Ridge", "RF", "MLP", "PINN-A"]
    order_b = ["CNN", "PINN"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for ax, order, title in [(axes[0], order_a, "Panel A: 10 HI input"),
                             (axes[1], order_b, "Panel B: CV sequence + 10 HI")]:
        d = s.set_index("model").loc[order]
        y = np.arange(len(order))[::-1]
        colors = [C.get(m, "#888888") for m in order]
        ax.barh(y, d["MAE_pp_mean"], xerr=d["MAE_pp_std"], color=colors,
                alpha=0.85, height=0.62, error_kw=dict(lw=1, capsize=3, ecolor="#333333"))
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels([d.loc[m, "label"] for m in order])
        for yy, m in zip(y, order):
            v = d.loc[m, "MAE_pp_mean"]
            sd = d.loc[m, "MAE_pp_std"]
            txt = f"{v:.3f}" + (f" ± {sd:.3f}" if sd > 0 else "")
            ax.text(v * 1.08, yy, txt, va="center", fontsize=8)
        rf = s.set_index("model").loc["RF", "MAE_pp_mean"]
        if "RF" in order:
            ax.axvline(rf, color=C["RF"], ls="--", lw=1, alpha=0.8)
        ax.set_xlabel("Test MAE (pp, log scale)")
        ax.set_title(title, fontsize=10, loc="left")
        if order == order_b:
            ax.set_xlim(0.25, 0.6)
            ax.xaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.5]))
        else:
            ax.set_xlim(0.24, 4.0)
            ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1.0, 2.0]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].text(0.02, 1.02, "", transform=axes[0].transAxes, fontsize=7)
    fig.tight_layout()
    save(fig, "fig_pinn_main_mae")


# --------------------------------------------------------------------------- #
# 2. seed dots
# --------------------------------------------------------------------------- #
def fig_seed_dots():
    d = pd.read_csv(OUT / "main_per_seed_test.csv")
    order = ["MLP", "PINN-A", "CNN", "PINN"]
    labels = {"PINN-A-v1": "PINN-A v1 (bad schedule)", "MLP": "MLP / A5 (no physics)",
              "PINN-A": "PINN-A (fix)", "CNN": "CNN / N2 (no physics)",
              "PINN": "PINN"}
    rf = d[(d.model == "RF")].MAE_pp.iloc[0]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, m in enumerate(order):
        g = d[d.model == m]
        y = np.full(len(g), i) + np.linspace(-0.08, 0.08, len(g))
        ax.scatter(g.MAE_pp, y, s=42, color=C.get(m, "#888888"), alpha=0.9,
                   edgecolor="white", linewidth=0.5, zorder=3)
        for j, (_, r) in enumerate(g.iterrows()):
            ax.text(r.MAE_pp + 0.004, y[j], f"s{int(r.seed)}", va="center", fontsize=7,
                    color="#444444")
    ax.axvline(rf, color=C["RF"], ls="--", lw=1.2)
    ax.text(rf + 0.002, len(order) - 0.35, f"RF ensemble {rf:.3f}",
            color=C["RF"], fontsize=8, va="bottom")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[m] for m in order])
    ax.set_xlabel("Test MAE (pp)")
    ax.set_xlim(0.30, 0.62)
    ax.set_ylim(-0.6, len(order) - 0.25)
    ax.set_title("Seed-to-seed variability on the frozen test split", fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, "fig_pinn_seed_dots")


# --------------------------------------------------------------------------- #
# 3. scatter
# --------------------------------------------------------------------------- #
def fig_scatter():
    t, _ = load_preds()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), sharex=True, sharey=True)
    for ax, m in zip(axes, ["PINN-A", "PINN"]):
        y = t.SOH_pct.values
        p = t[m].values
        e = np.abs(p - y)
        ax.scatter(y, p, s=4, alpha=0.18, color=C[m], linewidths=0, rasterized=True)
        lim = [max(20, min(y.min(), p.min()) - 3), 102]
        ax.plot(lim, lim, color="#111111", lw=1, ls="--")
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_xlabel("True SOH (%)")
        ax.set_title(f"{m} (seed 42): MAE {e.mean():.3f} pp", fontsize=10, loc="left")
        ax.text(0.03, 0.95, f"RMSE {np.sqrt(np.mean(e**2)):.3f} pp\nmax |err| {e.max():.1f} pp",
                transform=ax.transAxes, va="top", fontsize=8)
    axes[0].set_ylabel("Predicted SOH (%)")
    fig.tight_layout()
    save(fig, "fig_pinn_scatter")


# --------------------------------------------------------------------------- #
# 4. trajectories
# --------------------------------------------------------------------------- #
def _runs(mask):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i - 1)); s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


CELLS = ["MATR_b1c44", "MATR_b2c26", "MATR_b2c28", "MATR_b4c14", "MATR_b4c37", "MATR_b4c6"]


def fig_trajectories():
    t, _ = load_preds()
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4))
    for ax, cell in zip(axes.ravel(), CELLS):
        g = t[t.cell_id == cell].sort_values("cycle_number")
        x = g.cycle_number.values
        for a, b in _runs(g.switch.values):
            ax.axvspan(x[a], x[b], color="#C94F4F", alpha=0.08, lw=0)
        ax.plot(x, g.SOH_pct, color=C["true"], lw=1.6, label="True")
        ax.plot(x, g.pred_rf, color=C["RF"], lw=1.1, alpha=0.9, label="RF")
        ax.plot(x, g["PINN-A"], color=C["PINN-A"], lw=1.0, alpha=0.9, label="PINN-A")
        ax.plot(x, g["PINN"], color=C["PINN"], lw=1.1, alpha=0.9, label="PINN")
        e_a = np.abs(g["PINN-A"] - g.SOH_pct).mean()
        e_b = np.abs(g["PINN"] - g.SOH_pct).mean()
        e_r = np.abs(g.pred_rf - g.SOH_pct).mean()
        ax.set_title(cell, fontsize=9.5, loc="left")
        ax.text(0.02, 0.03, f"MAE  RF {e_r:.2f} | A {e_a:.2f} | B {e_b:.2f}",
                transform=ax.transAxes, fontsize=7.5)
        ax.set_xlabel("Cycle")
        ax.set_ylabel("SOH (%)")
        if cell == CELLS[0]:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.945), fontsize=8)
    fig.suptitle("Test-cell trajectories; red bands = protocol-switch cycles "
                 "(CCCT<20 s or CVCT_ratio>0.9 or I0>2 A)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    save(fig, "fig_pinn_trajectories")


# --------------------------------------------------------------------------- #
# 5. bins + protocol
# --------------------------------------------------------------------------- #
def fig_bins():
    g = pd.read_csv(OUT / "grouped_test.csv")
    models = ["RF", "PINN-A", "PINN", "CNN"]
    bins = ["<60", "60-70", "70-75", "75-80", "80-85", "85-90", "90-95", "95-100"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    width = 0.2
    xx = np.arange(len(bins))
    for k, m in enumerate(models):
        d = (g[(g.group_type == "soh_bin") & (g.model == m)]
             .groupby("group")["MAE_pp"].mean().reindex(bins))
        ax.bar(xx + (k - 1.5) * width, d.values, width=width, color=C[m], label=m, alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylim(0.18, 9)
    ax.set_xticks(xx); ax.set_xticklabels(bins, rotation=30)
    ax.set_ylabel("MAE (pp, log scale)")
    ax.set_xlabel("SOH bin (%)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.yaxis.set_major_locator(FixedLocator([0.2, 0.3, 0.5, 1, 2, 5]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title("Error by SOH bin (test)", fontsize=10, loc="left")
    ax = axes[1]
    rows = []
    for m in models:
        d = (g[(g.group_type == "protocol_switch") & (g.model == m)]
             .groupby("group").agg(MAE_pp=("MAE_pp", "mean"), n=("n", "first")))
        rows.append((m, d.loc["False", "MAE_pp"], d.loc["True", "MAE_pp"], d.loc["True", "n"]))
    xx = np.arange(len(models))
    ax.bar(xx - 0.18, [r[1] for r in rows], 0.36, color="#9CA3AF", label="normal")
    ax.bar(xx + 0.18, [r[2] for r in rows], 0.36, color="#C94F4F", label="protocol switch")
    ax.set_yscale("log"); ax.set_xticks(xx); ax.set_xticklabels(models, rotation=20)
    ax.set_ylabel("MAE (pp, log scale)")
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Protocol switch: 9.0% of cycles, ~60% of total abs error", fontsize=9.5,
                 loc="left")
    for i, r in enumerate(rows):
        ax.text(i + 0.18, r[2] * 1.08, f"{r[2]:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_pinn_bins_protocol")


# --------------------------------------------------------------------------- #
# 6. ablation
# --------------------------------------------------------------------------- #
def fig_ablation():
    d = pd.read_csv(OUT / "ablation_test.csv")
    b = pd.read_csv(OUT / "ablation_bootstrap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, fam, title in [(axes[0], "A", "PINN-A ablations (vs A0, seed 42)"),
                           (axes[1], "B", "PINN ablations (vs B1, seed 42)")]:
        dd = d[d.family == fam]
        ref = "A0" if fam == "A" else "B1"
        dd = dd[dd.ablation != ref]
        bb = b[b.family == fam].set_index("comparison")
        rows = []
        for _, r in dd.iterrows():
            alt = f"{r.ablation} vs {ref}"
            rows.append((r.ablation, r.dMAE_vs_ref_pp,
                         bb.loc[alt, "ci95_low"], bb.loc[alt, "ci95_high"]))
        rows = sorted(rows, key=lambda z: z[1])
        y = np.arange(len(rows)); vals = np.array([z[1] for z in rows])
        colors = ["#2E8B57" if v < 0 else "#C94F4F" for v in vals]
        ax.barh(y, vals, color=colors, alpha=0.85, height=0.6)
        ax.errorbar(vals, y,
                    xerr=[vals - np.array([z[2] for z in rows]),
                          np.array([z[3] for z in rows]) - vals],
                    fmt="none", ecolor="#333333", capsize=3, lw=1)
        ax.axvline(0, color="#111111", lw=0.9)
        ax.set_yticks(y); ax.set_yticklabels([z[0] for z in rows])
        ax.set_xlabel("Δ test MAE vs reference (pp; >0 = term removed hurts)")
        ax.set_title(title, fontsize=10, loc="left")
        for yy, z in zip(y, rows):
            ax.text(z[1] + (0.0015 if z[1] >= 0 else -0.0015), yy,
                    f"{z[1]:+.4f}", va="center", ha="left" if z[1] >= 0 else "right",
                    fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_pinn_ablation")


# --------------------------------------------------------------------------- #
# 7. training curves
# --------------------------------------------------------------------------- #
def fig_training():
    h = pd.read_csv(OUT / "history_long.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    ax = axes[0]
    for run, color, ls, lab in [
        ("pinn_a_fix__A0_seed42", C["PINN-A"], "-", "A0 fix s42"),
        ("pinn_a_fix__A0_seed43", C["PINN-A"], "-", None),
        ("pinn_a_fix__A0_seed44", C["PINN-A"], "-", None),
        ("pinn_a_fix__A5_seed42", C["MLP"], "--", "A5 no physics"),
        ("pinn_a_v1__A0_seed42", "#B45309", ":", "A0 v1 s42 (old schedule)"),
        ("pinn_a_v1__A0_seed43", "#B45309", ":", None),
        ("pinn_a_v1__A0_seed44", "#B45309", ":", None),
    ]:
        g = h[h.run == run]
        if len(g) == 0:
            continue
        lab = lab if run.endswith("42") or run.startswith("pinn_a_fix__A5") else None
        ax.plot(g.epoch, g.val_MAE_pp, color=color, ls=ls, lw=1.1, alpha=0.85, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MAE (pp, log scale)")
    ax.set_title("PINN-A training: fixed vs old schedule", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    for run, color, ls in [("route_b_cloud__B1_seed42", C["PINN"], "-"),
                           ("route_b_cloud__B1_seed43", C["PINN"], "-"),
                           ("route_b_cloud__B1_seed44", C["PINN"], "-"),
                           ("route_b_cloud__N2_seed42", C["CNN"], "--"),
                           ("route_b_cloud__N2_seed43", C["CNN"], "--"),
                           ("route_b_cloud__N2_seed44", C["CNN"], "--")]:
        g = h[h.run == run]
        if len(g):
            lab = None
            if run.endswith("42"):
                lab = "PINN" if "__B1_" in run else "CNN / N2"
            ax.plot(g.epoch, g.val_MAE_pp, color=color, ls=ls, lw=1.0, alpha=0.8, label=lab)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MAE (pp)")
    ax.set_title("PINN vs CNN (same architecture/input, different loss)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "fig_pinn_training")


# --------------------------------------------------------------------------- #
# 8. per-cell scatter
# --------------------------------------------------------------------------- #
def fig_percell():
    pc = pd.read_csv(OUT / "per_cell_test.csv")
    def c(m, s): return pc[(pc.model == m) & (pc.seed.astype(str) == str(s))].set_index("cell_id")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), sharey=False)
    for ax, (a, b, name) in zip(axes, [("PINN", "CNN", "PINN vs CNN"), ("PINN-A", "RF", "PINN-A vs RF")]):
        da, db = c(a, 42), c(b, "ens" if b in ("RF", "Ridge") else 42)
        idx = da.index.intersection(db.index)
        x = db.loc[idx, "MAE_pp"]; y = da.loc[idx, "MAE_pp"]
        batch = da.loc[idx, "batch"]
        for bt, marker in zip(["b1", "b2", "b3", "b4"], ["o", "s", "^", "D"]):
            m = batch == bt
            ax.scatter(x[m], y[m], s=28, marker=marker, alpha=0.8, label=bt,
                       edgecolor="white", linewidth=0.4)
        lim = [0, max(x.max(), y.max()) * 1.12]
        ax.plot(lim, lim, color="#111111", ls="--", lw=0.9)
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_xlabel(f"{b} per-cell MAE (pp)"); ax.set_ylabel(f"{a} per-cell MAE (pp)")
        better = int((y < x).sum())
        ax.set_title(f"{name}: {better}/36 cells better", fontsize=10, loc="left")
        for cell in ["MATR_b1c44", "MATR_b2c26", "MATR_b2c28", "MATR_b4c14"]:
            if cell in idx:
                ax.annotate(cell.replace("MATR_", ""), (x.loc[cell], y.loc[cell]),
                            xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.legend(frameon=False, fontsize=7, title="batch", title_fontsize=7)
    fig.tight_layout()
    save(fig, "fig_pinn_percell")


# --------------------------------------------------------------------------- #
# 9. failure cases: trajectory + CV curve
# --------------------------------------------------------------------------- #
FAIL = ["MATR_b1c44", "MATR_b2c26", "MATR_b2c28", "MATR_b4c14"]


def fig_failure():
    t, _ = load_preds()
    fig, axes = plt.subplots(len(FAIL), 2, figsize=(12, 10),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    for r, cell in enumerate(FAIL):
        g = t[t.cell_id == cell].sort_values("cycle_number")
        ax = axes[r, 0]
        x = g.cycle_number.values
        for a, b in _runs(g.switch.values):
            ax.axvspan(x[a], x[b], color="#C94F4F", alpha=0.08, lw=0)
        ax.plot(x, g.SOH_pct, color=C["true"], lw=1.5, label="True")
        ax.plot(x, g.pred_rf, color=C["RF"], lw=1.0, label="RF")
        ax.plot(x, g["PINN-A"], color=C["PINN-A"], lw=1.0, label="PINN-A")
        ax.plot(x, g["PINN"], color=C["PINN"], lw=1.1, label="PINN")
        j = (g["PINN"] - g.SOH_pct).abs().idxmax()
        ax.scatter([g.loc[j, "cycle_number"]], [g.loc[j, "SOH_pct"]], s=30,
                   facecolor="none", edgecolor="#111111", zorder=5)
        ax.set_title(f"{cell}: SOH trajectory", fontsize=9, loc="left")
        ax.set_xlabel("Cycle"); ax.set_ylabel("SOH (%)")
        if r == 0:
            ax.legend(frameon=False, fontsize=7, ncol=2)
        # CV curve
        ax = axes[r, 1]
        z = np.load(ROOT / "outputs" / "cv_sequences" / f"{cell}.npz")
        ci = int(g.loc[j, "cycle_index"])
        u = np.linspace(0, 1, z["seq"].shape[1])
        # 该电芯首/中/末 CV 曲线（mask 有效）
        picks = [g.cycle_index.iloc[0], g.cycle_index.iloc[len(g) // 2], g.cycle_index.iloc[-1]]
        for k, pci in enumerate(picks):
            m = z["mask"][pci] > 0
            ax.plot(u[m], z["seq"][pci][m], color="#9CA3AF", lw=1.0,
                    label="first/mid/last" if k == 0 else None)
        m = z["mask"][ci] > 0
        ax.plot(u[m], z["seq"][ci][m], color="#C94F4F", lw=1.8,
                label=f"max-error cycle {int(g.loc[j, 'cycle_number'])}")
        ax.set_xlabel("Normalised CV time u"); ax.set_ylabel("I / I0")
        ax.set_title(f"CV curve | I0={g.loc[j,'i0']:.2f} A, CCCT={g.loc[j,'CCCT']:.0f} s, "
                     f"CVCT_ratio={g.loc[j,'CVCT_ratio']:.2f}, SOH={g.loc[j,'SOH_pct']:.1f}%",
                     fontsize=8.2, loc="left")
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig_pinn_failure_cases")


def main():
    fig_main()
    fig_seed_dots()
    fig_scatter()
    fig_trajectories()
    fig_bins()
    fig_ablation()
    fig_training()
    fig_percell()
    fig_failure()
    print("Figures ->", FIG)


if __name__ == "__main__":
    main()
