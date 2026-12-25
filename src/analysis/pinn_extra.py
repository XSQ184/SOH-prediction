# -*- coding: utf-8 -*-
"""补充分析：误差归因、预测平滑性、拉伸指数拟合汇总。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pinn_analysis"

FILTERS = ["label_valid", "model_eligible", "cv_window_ok"]


def base_test() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "outputs" / "features.csv", low_memory=False)
    for c in FILTERS:
        df = df[df[c].fillna(False).astype(bool)]
    return df[df.split == "test"].sort_values(["cell_id", "cycle_number"]).reset_index(drop=True)


def main():
    t = base_test()
    p = pd.read_csv(ROOT / "outputs" / "predictions.csv")
    p = p[p.split == "test"].sort_values(["cell_id", "cycle_number"])
    t = t.merge(p[["cell_id", "cycle_number", "pred_rf"]], on=["cell_id", "cycle_number"], how="left")

    def add(name, rel):
        q = pd.read_csv(ROOT / rel)[["cell_id", "cycle_number", "pred_pp"]]
        t[name] = t[["cell_id", "cycle_number"]].merge(q, on=["cell_id", "cycle_number"],
                                                      how="left")["pred_pp"]

    add("PINN-A", "outputs/pinn_a_cloud/pinn_a_fix/pred_test_A0_seed42.csv")
    add("PINN", "outputs/route_b_cloud/pred_test_B1_seed42.csv")
    add("CNN", "outputs/route_b_cloud/pred_test_N2_seed42.csv")
    add("MLP", "outputs/pinn_a_cloud/pinn_a_fix/pred_test_A5_seed42.csv")
    t["switch"] = (t.CCCT < 20) | (t.CVCT_ratio > 0.9) | (t.i0 > 2)
    t["low80"] = t.SOH_pct < 80

    # ---------- 误差归因 ----------
    rows = []
    for m in ["pred_rf", "PINN-A", "PINN", "CNN", "MLP"]:
        e = (t[m] - t.SOH_pct).abs()
        rows.append({
            "model": "RF" if m == "pred_rf" else m,
            "n": len(t), "total_abs_error": e.sum(),
            "switch_n": int(t.switch.sum()), "switch_row_share": float(t.switch.mean()),
            "switch_error_share": float(e[t.switch].sum() / e.sum()),
            "low80_n": int(t.low80.sum()), "low80_row_share": float(t.low80.mean()),
            "low80_error_share": float(e[t.low80].sum() / e.sum()),
        })
    attr = pd.DataFrame(rows)
    attr.to_csv(OUT / "error_attribution.csv", index=False, encoding="utf-8-sig")

    # ---------- 预测平滑性 ----------
    rows = []
    for cell, g in t.groupby("cell_id"):
        g = g.sort_values("cycle_number")
        dk = np.diff(g.cycle_number.to_numpy())
        dt = np.diff(g.SOH_pct.to_numpy())
        ok = dk == 1
        for m in ["pred_rf", "PINN-A", "PINN", "CNN", "MLP"]:
            dp = np.diff(g[m].to_numpy())[ok]
            a = dt[ok]
            if len(a) < 5 or a.std() < 1e-12:
                continue
            rows.append({
                "cell_id": cell, "model": "RF" if m == "pred_rf" else m,
                "delta_std_ratio": dp.std() / a.std(),
                "pos_true": float((a > 0).mean()),
                "pos_pred": float((dp > 0).mean()),
                "corr_delta": float(np.corrcoef(a, dp)[0, 1]) if dp.std() > 0 else np.nan,
                "regen_recall": float(((dp > 0) & (a > 0)).sum() / max((a > 0).sum(), 1)),
            })
    smooth = pd.DataFrame(rows)
    smooth.to_csv(OUT / "smoothness_by_cell.csv", index=False, encoding="utf-8-sig")
    sm = smooth.groupby("model").agg(
        delta_std_ratio_median=("delta_std_ratio", "median"),
        delta_std_ratio_mean=("delta_std_ratio", "mean"),
        pos_true=("pos_true", "mean"), pos_pred=("pos_pred", "mean"),
        corr_delta=("corr_delta", "mean"), regen_recall=("regen_recall", "mean"),
    ).reset_index()
    sm.to_csv(OUT / "smoothness_summary.csv", index=False, encoding="utf-8-sig")

    # ---------- 拉伸指数汇总 ----------
    r = pd.read_csv(OUT / "stretched_exp_fit_train.csv").dropna(subset=["R2"])
    summary = {
        "n_fitted": int(len(r)),
        "R2_median": float(r.R2.median()),
        "R2_p05": float(r.R2.quantile(0.05)),
        "R2_min": float(r.R2.min()),
        "share_R2_ge_0.90": float((r.R2 >= 0.90).mean()),
        "share_R2_ge_0.95": float((r.R2 >= 0.95).mean()),
        "tau_median": float(r.tau.median()),
        "beta_median": float(r.beta.median()),
        "rinf_median": float(r.rinf.median()),
    }
    (OUT / "stretched_exp_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- RF 也纳入失败候选 ----------
    rows = []
    for key, m in [("RF", "pred_rf"), ("PINN-A", "PINN-A"), ("PINN", "PINN"),
                   ("CNN", "CNN"), ("MLP", "MLP")]:
        e = (t[m] - t.SOH_pct).abs()
        tmp = t[["cell_id", "cycle_number", "SOH_pct", "batch", "i0", "CCCT",
                 "CVCT_ratio", "switch"]].copy()
        tmp["pred"] = t[m]; tmp["err"] = t[m] - t.SOH_pct; tmp["abs_err"] = e
        for cell, g in tmp.groupby("cell_id"):
            j = g["abs_err"].idxmax()
            rows.append({
                "model": key, "cell_id": cell, "cell_MAE_pp": g["abs_err"].mean(),
                "max_abs_error_pp": g.loc[j, "abs_err"],
                "max_error_cycle": int(g.loc[j, "cycle_number"]),
                "y_true_pp": g.loc[j, "SOH_pct"], "y_pred_pp": g.loc[j, "pred"],
                "bias_pp": g["err"].mean(), "batch": g.loc[j, "batch"],
                "I0_at_max": g.loc[j, "i0"], "CCCT_at_max": g.loc[j, "CCCT"],
                "CVCT_ratio_at_max": g.loc[j, "CVCT_ratio"],
                "protocol_switch_at_max": bool(g.loc[j, "switch"]),
            })
    pd.DataFrame(rows).sort_values(["model", "cell_MAE_pp"], ascending=[True, False]) \
        .to_csv(OUT / "failure_candidates_all.csv", index=False, encoding="utf-8-sig")

    print(attr.to_string(index=False))
    print()
    print(pd.read_csv(OUT / "smoothness_summary.csv").round(4).to_string(index=False))
    print()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nWrote extra outputs ->", OUT)


if __name__ == "__main__":
    main()
