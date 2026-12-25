# -*- coding: utf-8 -*-
"""PINN-A / PINN 结果统计分析（PLAN §14–§16 口径）。

输入（只读）:
  outputs/features.csv
  outputs/predictions.csv                     # Ridge / RF ensemble
  outputs/pinn_a_cloud/pinn_a_fix/pred_test_* # PINN-A 修正版
  outputs/archive/pinn_a_v1/pred_test_*     # PINN-A 首版（训练协议对照，已归档）
  outputs/route_b_cloud/pred_test_*           # N2 / PINN / 消融
  outputs/*/metrics_all.csv, history_*.csv, run_*.json

输出:
  outputs/pinn_analysis/*.csv
  outputs/pinn_analysis/summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "pinn_analysis"
OUT.mkdir(parents=True, exist_ok=True)

FILTERS = ["label_valid", "model_eligible", "cv_window_ok"]
SEEDS3 = [42, 43, 44]
RNG = np.random.default_rng(20261213)
N_BOOT = 1000

# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_base() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(ROOT / "outputs" / "features.csv", low_memory=False)
    for c in FILTERS:
        df = df[df[c].fillna(False).astype(bool)]
    df = df[df["split"].isin(["train", "val", "test"])].copy()
    df = df.sort_values(["split", "cell_id", "cycle_number"]).reset_index(drop=True)
    df["protocol_switch"] = (df["CCCT"] < 20) | (df["CVCT_ratio"] > 0.9) | (df["i0"] > 2)
    bins = [0, 60, 70, 75, 80, 85, 90, 95, 100.01]
    labels = ["<60", "60-70", "70-75", "75-80", "80-85", "85-90", "90-95", "95-100"]
    df["soh_bin"] = pd.cut(df["SOH_pct"], bins, right=False, labels=labels)
    val = df[df["split"] == "val"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    return val, test


def load_pred_file(path: Path, base: pd.DataFrame, col: str = "pred_pp") -> np.ndarray:
    p = pd.read_csv(path)
    m = base[["cell_id", "cycle_number"]].merge(
        p[["cell_id", "cycle_number", col]], on=["cell_id", "cycle_number"],
        how="left", validate="one_to_one",
    )
    if m[col].isna().any():
        raise RuntimeError(f"{path}: {int(m[col].isna().sum())} unmatched rows")
    return m[col].to_numpy(dtype=float)


def build_test_table(test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """返回 test 表（含所有模型/seed 的预测列）与元信息。"""
    preds = pd.read_csv(ROOT / "outputs" / "predictions.csv")
    preds = preds[preds["split"] == "test"].sort_values(["cell_id", "cycle_number"])
    # predictions.csv 行序与 features.csv 的 test 行序一致；merge 校验
    p_test = preds[["cell_id", "cycle_number", "pred_ridge", "pred_rf"]]
    t = test.merge(p_test, on=["cell_id", "cycle_number"], how="left", validate="one_to_one")
    if t[["pred_ridge", "pred_rf"]].isna().any().any():
        raise RuntimeError("Ridge/RF predictions not aligned")

    cols = {"Ridge": ["pred_ridge"], "RF": ["pred_rf"]}

    def add(model: str, path: Path):
        t[model] = load_pred_file(path, test)
        cols.setdefault(model, []).append(model)

    # PINN-A 修正版
    a_fix = ROOT / "outputs" / "pinn_a_cloud" / "pinn_a_fix"
    for s in SEEDS3:
        add(f"PINN-A/s{s}", a_fix / f"pred_test_A0_seed{s}.csv")
    for ab in ["A1", "A2", "A3", "A4", "A5"]:
        add(f"{ab}/s42", a_fix / f"pred_test_{ab}_seed42.csv")
    # PINN-A 首版（对照训练协议）
    a_v1 = ROOT / "outputs" / "archive" / "pinn_a_v1"
    for s in SEEDS3:
        add(f"PINN-Av1/s{s}", a_v1 / f"pred_test_A0_seed{s}.csv")
    add("A5v1/s42", a_v1 / "pred_test_A5_seed42.csv")
    # 路线 B
    b = ROOT / "outputs" / "route_b_cloud"
    for s in SEEDS3:
        add(f"CNN/s{s}", b / f"pred_test_N2_seed{s}.csv")
        add(f"PINN/s{s}", b / f"pred_test_B1_seed{s}.csv")
    for ab in ["B2", "B3", "B5"]:
        add(f"{ab}/s42", b / f"pred_test_{ab}_seed42.csv")

    return t, cols


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def metrics_block(sub: pd.DataFrame, pred: np.ndarray) -> dict:
    y = sub["SOH_pct"].to_numpy(dtype=float)
    p = np.asarray(pred, dtype=float)
    err = p - y
    per_cell = pd.DataFrame({"cell_id": sub["cell_id"].to_numpy(), "e": np.abs(err)}) \
        .groupby("cell_id")["e"].mean()
    return {
        "n": int(len(y)),
        "n_cells": int(sub["cell_id"].nunique()),
        "MAE_pp": float(np.mean(np.abs(err))),
        "RMSE_pp": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(r2_score(y, p)),
        "MAE_macro_pp": float(per_cell.mean()),
        "worst_cell_MAE_pp": float(per_cell.max()),
        "bias_pp": float(np.mean(err)),
    }


def per_cell_table(sub: pd.DataFrame, pred: np.ndarray, model: str, seed: str) -> pd.DataFrame:
    tmp = sub[["cell_id", "batch", "SOH_pct"]].copy()
    tmp["pred"] = pred
    tmp["err"] = tmp["pred"] - tmp["SOH_pct"]
    tmp["abs_err"] = tmp["err"].abs()
    rows = []
    for cell, g in tmp.groupby("cell_id"):
        rows.append({
            "model": model, "seed": seed, "cell_id": cell, "batch": g["batch"].iloc[0],
            "n": len(g), "MAE_pp": g["abs_err"].mean(),
            "RMSE_pp": np.sqrt((g["err"] ** 2).mean()),
            "bias_pp": g["err"].mean(), "max_abs_error_pp": g["abs_err"].max(),
            "soh_min": g["SOH_pct"].min(), "soh_max": g["SOH_pct"].max(),
        })
    return pd.DataFrame(rows)


def grouped_table(sub: pd.DataFrame, pred: np.ndarray, model: str, seed: str) -> pd.DataFrame:
    tmp = sub[["cell_id", "batch", "soh_bin", "protocol_switch",
               "i0", "CCCT", "CVCT_ratio", "SOH_pct"]].copy()
    tmp["pred"] = pred
    tmp["err"] = tmp["pred"] - tmp["SOH_pct"]
    tmp["abs_err"] = tmp["err"].abs()
    rows = []

    def add(group_col, gname):
        for key, g in tmp.groupby(group_col, observed=True):
            rows.append({
                "model": model, "seed": seed, "group_type": gname, "group": str(key),
                "n": len(g), "n_cells": g["cell_id"].nunique(),
                "MAE_pp": g["abs_err"].mean(),
                "RMSE_pp": np.sqrt((g["err"] ** 2).mean()),
                "bias_pp": g["err"].mean(),
            })

    add("batch", "batch")
    add("soh_bin", "soh_bin")
    add("protocol_switch", "protocol_switch")
    # 报告 §6.4 的三个协议子群
    for name, mask in {
        "I0_le_2A": tmp["i0"] <= 2, "I0_gt_2A": tmp["i0"] > 2,
        "CCCT_ge_20s": tmp["CCCT"] >= 20, "CCCT_lt_20s": tmp["CCCT"] < 20,
        "CVCT_ratio_le_0.9": tmp["CVCT_ratio"] <= 0.9,
        "CVCT_ratio_gt_0.9": tmp["CVCT_ratio"] > 0.9,
    }.items():
        g = tmp[mask]
        rows.append({
            "model": model, "seed": seed, "group_type": "protocol_subgroup", "group": name,
            "n": len(g), "n_cells": g["cell_id"].nunique(),
            "MAE_pp": g["abs_err"].mean(),
            "RMSE_pp": np.sqrt((g["err"] ** 2).mean()),
            "bias_pp": g["err"].mean(),
        })
    return pd.DataFrame(rows)


def bootstrap_delta(cell_mae_a: pd.Series, cell_mae_b: pd.Series) -> dict:
    """按电芯配对 bootstrap（1000 次）比较两个模型的 per-cell MAE。"""
    idx = cell_mae_a.index.intersection(cell_mae_b.index)
    d = (cell_mae_a.loc[idx] - cell_mae_b.loc[idx]).to_numpy(dtype=float)
    n = len(d)
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        boots[i] = d[RNG.integers(0, n, n)].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2.0 * min(float((boots <= 0).mean()), float((boots >= 0).mean()))
    p = min(1.0, p)
    return {
        "delta_MAE_pp": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
        "p_value": p, "n_cells": int(n),
    }


# --------------------------------------------------------------------------- #
# model registry / main
# --------------------------------------------------------------------------- #
def main():
    val, test = load_base()
    t, _ = build_test_table(test)

    # ---------- 模型汇总 ----------
    model_specs = [
        # name, label, panel, input, physics, prediction columns
        ("Ridge", "Ridge", "A", "10 HI", "none", ["pred_ridge"]),
        ("RF", "RF (3-seed ens.)", "A", "10 HI", "none", ["pred_rf"]),
        ("MLP", "MLP / A5 (physics off)", "A", "10 HI", "none", ["A5/s42"]),
        ("PINN-A", "PINN-A (fix, 3 seeds)", "A", "10 HI", "mono+smooth+ODE+range",
         [f"PINN-A/s{s}" for s in SEEDS3]),
        ("PINN-A-v1", "PINN-A v1 protocol (3 seeds)", "A", "10 HI", "mono+smooth+ODE+range",
         [f"PINN-Av1/s{s}" for s in SEEDS3]),
        ("CNN", "1D-CNN / N2 (3 seeds)", "B", "CV seq + 10 HI", "none",
         [f"CNN/s{s}" for s in SEEDS3]),
        ("PINN", "PINN (3 seeds)", "B", "CV seq + 10 HI", "rec+mono+smooth+ODE+range",
         [f"PINN/s{s}" for s in SEEDS3]),
    ]

    summary_rows, seed_rows, percell_all, grouped_all = [], [], [], []
    cell_mae_by_model: dict[str, pd.DataFrame] = {}

    for key, label, panel, inp, phys, cols in model_specs:
        ms = []
        pc_cols = {}
        for col in cols:
            seed = col.split("/s")[-1] if "/s" in col else "ens"
            pred = t[col].to_numpy(dtype=float)
            m = metrics_block(t, pred)
            ms.append(m)
            seed_rows.append({"model": key, "label": label, "seed": seed, **m})
            pc = per_cell_table(t, pred, key, seed)
            percell_all.append(pc)
            pc_cols[seed] = pc.set_index("cell_id")["MAE_pp"]
            grouped_all.append(grouped_table(t, pred, key, seed))
        mm = pd.DataFrame(ms)
        summary_rows.append({
            "model": key, "label": label, "panel": panel, "input": inp, "physics": phys,
            "n_seeds": len(cols),
            "MAE_pp_mean": mm["MAE_pp"].mean(), "MAE_pp_std": mm["MAE_pp"].std(ddof=0),
            "RMSE_pp_mean": mm["RMSE_pp"].mean(), "RMSE_pp_std": mm["RMSE_pp"].std(ddof=0),
            "R2_mean": mm["R2"].mean(), "R2_std": mm["R2"].std(ddof=0),
            "MAE_macro_pp_mean": mm["MAE_macro_pp"].mean(),
            "MAE_macro_pp_std": mm["MAE_macro_pp"].std(ddof=0),
            "worst_cell_MAE_pp_mean": mm["worst_cell_MAE_pp"].mean(),
            "worst_cell_MAE_pp_std": mm["worst_cell_MAE_pp"].std(ddof=0),
            "bias_pp_mean": mm["bias_pp"].mean(),
            "n": int(mm["n"].iloc[0]), "n_cells": int(mm["n_cells"].iloc[0]),
        })
        # 逐电芯：seed 平均
        pc_all = pd.concat([percell_all[-len(cols) + i] for i in range(len(cols))])
        pc_mean = pc_all.groupby("cell_id").agg(
            batch=("batch", "first"), n=("n", "first"),
            MAE_pp=("MAE_pp", "mean"), MAE_pp_std=("MAE_pp", "std"),
            RMSE_pp=("RMSE_pp", "mean"), bias_pp=("bias_pp", "mean"),
            max_abs_error_pp=("max_abs_error_pp", "mean"),
            soh_min=("soh_min", "first"), soh_max=("soh_max", "first"),
        ).reset_index()
        pc_mean.insert(0, "model", key)
        pc_mean["seed"] = "mean" if len(cols) > 1 else cols[0].split("/s")[-1]
        percell_all.append(pc_mean)
        cell_mae_by_model[key] = pc_mean.set_index("cell_id")["MAE_pp"]

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "main_summary_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(seed_rows).to_csv(OUT / "main_per_seed_test.csv", index=False, encoding="utf-8-sig")
    pd.concat(percell_all).drop_duplicates(["model", "seed", "cell_id"]) \
        .to_csv(OUT / "per_cell_test.csv", index=False, encoding="utf-8-sig")
    pd.concat(grouped_all).to_csv(OUT / "grouped_test.csv", index=False, encoding="utf-8-sig")

    # ---------- 消融 ----------
    ablation_specs = [
        ("A", "A0", "PINN-A/s42"), ("A", "A1", "A1/s42"), ("A", "A2", "A2/s42"),
        ("A", "A3", "A3/s42"), ("A", "A4", "A4/s42"), ("A", "A5", "A5/s42"),
        ("B", "B1", "PINN/s42"), ("B", "B2", "B2/s42"), ("B", "B3", "B3/s42"),
        ("B", "B5", "B5/s42"),
    ]
    abl_rows, abl_boot = [], []
    base_col = {"A": "A0", "B": "B1"}
    base_pred_col = {"A": "PINN-A/s42", "B": "PINN/s42"}
    for fam, ab, col in ablation_specs:
        pred = t[col].to_numpy(dtype=float)
        m = metrics_block(t, pred)
        pc = per_cell_table(t, pred, ab, "s42").set_index("cell_id")["MAE_pp"]
        base_pc = per_cell_table(t, t[base_pred_col[fam]].to_numpy(dtype=float),
                                 base_col[fam], "s42").set_index("cell_id")["MAE_pp"]
        base_m = metrics_block(t, t[base_pred_col[fam]].to_numpy(dtype=float))
        b = bootstrap_delta(pc, base_pc)
        abl_rows.append({
            "family": fam, "ablation": ab, "reference": base_col[fam],
            "MAE_pp": m["MAE_pp"], "RMSE_pp": m["RMSE_pp"], "R2": m["R2"],
            "MAE_macro_pp": m["MAE_macro_pp"], "worst_cell_MAE_pp": m["worst_cell_MAE_pp"],
            "bias_pp": m["bias_pp"],
            "dMAE_vs_ref_pp": m["MAE_pp"] - base_m["MAE_pp"],
            "dRMSE_vs_ref_pp": m["RMSE_pp"] - base_m["RMSE_pp"],
            "dMAE_macro_vs_ref_pp": m["MAE_macro_pp"] - base_m["MAE_macro_pp"],
        })
        abl_boot.append({"family": fam, "comparison": f"{ab} vs {base_col[fam]}",
                         "seed": 42, **b})
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(OUT / "ablation_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(abl_boot).to_csv(OUT / "ablation_bootstrap.csv", index=False, encoding="utf-8-sig")

    # ---------- 统计检验 ----------
    comps = [
        ("PINN-A", "RF", "PINN-A vs RF"),
        ("PINN-A", "MLP", "PINN-A vs MLP (A5)"),
        ("PINN", "CNN", "PINN vs CNN (N2)"),
        ("PINN", "RF", "PINN vs RF"),
        ("PINN", "PINN-A", "PINN vs PINN-A"),
        ("PINN-A", "PINN-A-v1", "PINN-A fix vs v1 protocol"),
    ]
    boot_rows = []
    for a, b, name in comps:
        bs = bootstrap_delta(cell_mae_by_model[a], cell_mae_by_model[b])
        boot_rows.append({"comparison": name, "model_a": a, "model_b": b,
                          "seed_agg": "cell-MAE averaged over seeds", **bs})
    pd.DataFrame(boot_rows).to_csv(OUT / "pairwise_bootstrap.csv", index=False, encoding="utf-8-sig")

    # ---------- 训练历史 ----------
    hist_rows = []
    hist_files = []
    for d in ["archive/pinn_a_v1", "pinn_a_cloud/pinn_a_fix", "route_b_cloud"]:
        hist_files += sorted((ROOT / "outputs" / d).glob("history_*.csv"))
    hist_long = []
    for f in hist_files:
        h = pd.read_csv(f)
        run = f"{f.parent.name}__{f.stem.replace('history_', '')}"
        h.insert(0, "run", run)
        hist_long.append(h)
        best_i = int(h["val_MAE_pp"].idxmin())
        row = h.loc[best_i]
        has_terms = "l_data" in h.columns
        phys_cols = [c for c in ["l_data", "l_rec", "l_mono", "l_smooth", "l_ode", "l_range"] if c in h]
        lam_cols = [c for c in h.columns if c.endswith("_eff") and c.startswith("lam_")]
        # 物理项贡献（相对于数据项）在 best epoch
        contrib = {}
        for lam in lam_cols:
            key = lam.replace("lam_", "").replace("_eff", "")
            lcol = f"l_{key}"
            if lcol in h:
                contrib[key] = float(row[lam] * row[lcol] / max(row["l_data"], 1e-12))
        # ramp 完成后（phys_weight==1）平均贡献
        hn = h[h["phys_weight"] >= 0.999] if has_terms else h.iloc[0:0]
        mean_full = {}
        for lam in lam_cols:
            key = lam.replace("lam_", "").replace("_eff", "")
            lcol = f"l_{key}"
            if lcol in hn:
                ratio = (hn[lam] * hn[lcol] / hn["l_data"].clip(lower=1e-12)).mean()
                mean_full[key] = float(ratio)
        hist_rows.append({
            "run": run, "best_epoch": int(row["epoch"]), "final_epoch": int(h["epoch"].max()),
            "best_val_MAE_pp": float(row["val_MAE_pp"]),
            "val_MAE_at_best_plus10": float(h["val_MAE_pp"].iloc[min(best_i + 10, len(h) - 1)]),
            "phys_weight_at_best": float(row["phys_weight"]),
            "lr_at_best": float(row["lr"]),
            "l_data_at_best": float(row["l_data"]) if has_terms else float(row["train_loss"]),
            "contrib_at_best": json.dumps(contrib),
            "mean_contrib_after_ramp": json.dumps(mean_full),
            "l_range_all_zero": (bool(np.allclose(h["l_range"].fillna(0), 0.0))
                                 if "l_range" in h else None),
        })
    pd.DataFrame(hist_rows).to_csv(OUT / "history_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(hist_long).to_csv(OUT / "history_long.csv", index=False, encoding="utf-8-sig")

    # ---------- 失败案例候选 ----------
    fail_rows = []
    for key, col in [("PINN-A", "PINN-A/s42"), ("PINN", "PINN/s42"),
                     ("CNN", "CNN/s42"), ("MLP", "A5/s42")]:
        pred = t[col].to_numpy(dtype=float)
        err = pred - t["SOH_pct"].to_numpy(dtype=float)
        tmp = t[["cell_id", "cycle_number", "SOH_pct", "soh_bin", "batch", "i0",
                 "CCCT", "CVCT_ratio", "protocol_switch"]].copy()
        tmp["pred"] = pred
        tmp["err"] = err
        tmp["abs_err"] = np.abs(err)
        for cell, g in tmp.groupby("cell_id"):
            j = g["abs_err"].idxmax()
            fail_rows.append({
                "model": key, "cell_id": cell, "cell_MAE_pp": g["abs_err"].mean(),
                "max_abs_error_pp": g.loc[j, "abs_err"],
                "max_error_cycle": int(g.loc[j, "cycle_number"]),
                "y_true_pp": g.loc[j, "SOH_pct"], "y_pred_pp": g.loc[j, "pred"],
                "bias_pp": g["err"].mean(), "soh_min": g["SOH_pct"].min(),
                "soh_bin_at_max": str(g.loc[j, "soh_bin"]),
                "batch": g.loc[j, "batch"], "I0_at_max": g.loc[j, "i0"],
                "CCCT_at_max": g.loc[j, "CCCT"],
                "CVCT_ratio_at_max": g.loc[j, "CVCT_ratio"],
                "protocol_switch_at_max": bool(g.loc[j, "protocol_switch"]),
            })
    pd.DataFrame(fail_rows).sort_values(["model", "cell_MAE_pp"], ascending=[True, False]) \
        .to_csv(OUT / "failure_candidates.csv", index=False, encoding="utf-8-sig")

    # ---------- val/test 分布（解释 val-test gap） ----------
    dist_rows = []
    for sp, d in [("train", pd.read_csv(ROOT / "outputs/features.csv", low_memory=False)),
                  ("val", val), ("test", test)]:
        if sp == "train":
            dd = d.copy()
            for c in FILTERS:
                dd = dd[dd[c].fillna(False).astype(bool)]
            dd = dd[dd["split"] == "train"]
        else:
            dd = d
        dist_rows.append({
            "split": sp, "n": len(dd), "n_cells": dd["cell_id"].nunique(),
            "SOH_pct_mean": dd["SOH_pct"].mean(), "SOH_pct_std": dd["SOH_pct"].std(),
            "SOH_pct_min": dd["SOH_pct"].min(), "SOH_pct_median": dd["SOH_pct"].median(),
            "frac_below_80": float((dd["SOH_pct"] < 80).mean()),
            "frac_protocol_switch": float(((dd["CCCT"] < 20) |
                                           (dd["CVCT_ratio"] > 0.9) |
                                           (dd["i0"] > 2)).mean()),
        })
    pd.DataFrame(dist_rows).to_csv(OUT / "split_distribution.csv", index=False, encoding="utf-8-sig")

    # ---------- summary json ----------
    def get_summary(model):
        r = summary[summary.model == model].iloc[0]
        return {k: (float(r[k]) if isinstance(r[k], (int, float, np.floating)) else r[k])
                for k in ["MAE_pp_mean", "MAE_pp_std", "RMSE_pp_mean", "R2_mean",
                          "MAE_macro_pp_mean", "worst_cell_MAE_pp_mean"]}

    out = {
        "n_test": int(len(t)), "n_test_cells": int(t.cell_id.nunique()),
        "main": {m: get_summary(m) for m in summary.model},
        "ablation": abl[["ablation", "dMAE_vs_ref_pp", "dRMSE_vs_ref_pp",
                         "dMAE_macro_vs_ref_pp"]].to_dict(orient="records"),
        "bootstrap": pd.DataFrame(boot_rows)[["comparison", "delta_MAE_pp", "ci95_low",
                                              "ci95_high", "p_value"]].to_dict(orient="records"),
        "history": pd.read_csv(OUT / "history_summary.csv").to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print("\n--- ablation ---")
    print(abl[["family", "ablation", "MAE_pp", "dMAE_vs_ref_pp", "dRMSE_vs_ref_pp"]].to_string(index=False))
    print("\n--- bootstrap ---")
    print(pd.DataFrame(boot_rows)[["comparison", "delta_MAE_pp", "ci95_low", "ci95_high", "p_value"]].to_string(index=False))
    print("\nWrote", OUT)


if __name__ == "__main__":
    main()
