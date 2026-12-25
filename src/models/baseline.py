# -*- coding: utf-8 -*-
"""Ridge / Random Forest 公共基线 + 特征消融（路线 A）。

纪律：
  - 只用 train 拟合标准化/中位数；val 选超参数；test 默认不评。
  - 输入为 configs/features.yaml 冻结的 10 个 HI。
  - 消融在 val 上做：单特征 leave-one-out、类别移除、增量阶段。

Usage:
    python src/models/baseline.py --quick
    python src/models/baseline.py --ablation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_splits(features_csv: Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(features_csv, low_memory=False)
    for c in ["cv_window_ok", "model_eligible", "label_valid"]:
        if c in df.columns:
            df[c] = df[c].fillna(False).astype(bool)
    usable = df["cv_window_ok"] & df["model_eligible"] & df["label_valid"]
    parts = {}
    for name in ("train", "val", "test"):
        g = df[(df[cfg["split_column"]] == name) & usable].copy()
        if len(g) == 0:
            raise ValueError(f"split {name} has no usable rows")
        parts[name] = g
    return parts["train"], parts["val"], parts["test"]


def build_matrices(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame | None,
                   cfg: dict) -> tuple:
    """返回标准化后的 X 和 y（SOH 百分数）。中位数/标准化只用 train 拟合。"""
    feats = cfg["features"]
    logs = set(cfg.get("log1p", []))
    med = train[feats].median(numeric_only=True)

    def prep(g: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        X = g[feats].copy()
        X = X.fillna(med)
        for c in feats:
            if c in logs:
                X[c] = np.log1p(X[c].clip(lower=0))
        y = g[cfg["label"]].astype(float).to_numpy()
        return X, y

    Xtr, ytr = prep(train)
    Xva, yva = prep(val)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = pd.DataFrame(scaler.transform(Xtr), columns=feats, index=Xtr.index)
    Xva_s = pd.DataFrame(scaler.transform(Xva), columns=feats, index=Xva.index)
    out = (Xtr_s, ytr, Xva_s, yva)
    if test is not None:
        Xte, yte = prep(test)
        Xte_s = pd.DataFrame(scaler.transform(Xte), columns=feats, index=Xte.index)
        out += (Xte_s, yte)
    return out


def metrics_block(y: np.ndarray, pred: np.ndarray, groups: pd.Series) -> dict:
    """总体 + 逐电芯 macro + 最差电芯。"""
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    mae = float(mean_absolute_error(y, pred))
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    r2 = float(r2_score(y, pred))
    per_cell = pd.DataFrame({"g": groups.to_numpy(), "y": y, "p": pred})
    cell_mae = per_cell.groupby("g").apply(
        lambda d: mean_absolute_error(d["y"], d["p"]), include_groups=False
    )
    return {
        "n_samples": int(len(y)),
        "n_cells": int(groups.nunique()),
        "MAE_pp": round(mae, 4),
        "RMSE_pp": round(rmse, 4),
        "R2": round(r2, 4),
        "MAE_macro_pp": round(float(cell_mae.mean()), 4),
        "worst_cell_MAE_pp": round(float(cell_mae.max()), 4),
    }


def run_ridge(Xtr, ytr, Xva, yva, val_groups, alphas) -> tuple:
    best = None
    for a in alphas:
        model = Ridge(alpha=a).fit(Xtr, ytr)
        pred = model.predict(Xva)
        mae = mean_absolute_error(yva, pred)
        if best is None or mae < best["mae"]:
            best = {"alpha": a, "mae": mae, "model": model, "pred": pred}
    return best


def rf_configs(quick: bool) -> list[dict]:
    if quick:
        depths = [None, 10]
        leaves = [1, 5]
        mf = [1.0]
    else:
        depths = [None, 10, 20]
        leaves = [1, 2, 5]
        mf = [1.0, 0.5]
    return [{"max_depth": d, "min_samples_leaf": l, "max_features": m}
            for d in depths for l in leaves for m in mf]


def run_rf_search(Xtr, ytr, Xva, yva, quick: bool, seeds: list[int],
                  n_estimators: int = 500) -> tuple:
    results = []
    for params in rf_configs(quick):
        maes = []
        for seed in seeds:
            model = RandomForestRegressor(
                n_estimators=n_estimators, random_state=seed, n_jobs=-1, **params
            ).fit(Xtr, ytr)
            pred = model.predict(Xva)
            maes.append(mean_absolute_error(yva, pred))
        results.append({"params": params, "mae_mean": float(np.mean(maes)),
                        "mae_std": float(np.std(maes)), "maes": maes})
    best = min(results, key=lambda r: r["mae_mean"])
    return best, results


def fit_rf_ensemble(Xtr, ytr, Xva, params: dict, seeds: list[int],
                    n_estimators: int = 500) -> tuple:
    preds = []
    models = []
    for seed in seeds:
        model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=seed, n_jobs=-1, **params
        ).fit(Xtr, ytr)
        preds.append(model.predict(Xva))
        models.append(model)
    return np.mean(preds, axis=0), preds, models


def ablate(Xtr_full, ytr, Xva_full, yva, val_groups, cfg: dict,
           ridge_alpha: float, rf_params: dict, rf_seed: int = 42,
           n_estimators: int = 500) -> pd.DataFrame:
    feats = cfg["features"]
    cats = cfg.get("categories", {})
    stages = cfg.get("incremental_stages", {})

    settings = [("full", feats)]
    for f in feats:
        settings.append((f"minus_{f}", [x for x in feats if x != f]))
    for name, members in cats.items():
        subset = [x for x in feats if x not in members]
        if subset:
            settings.append((f"minus_category_{name}", subset))
    # 增量阶段：stage1, stage1+2, full
    if stages:
        s1 = [x for x in stages.get("stage1_core", []) if x in feats]
        s2 = [x for x in stages.get("stage2_decay", []) if x in feats]
        s3 = [x for x in stages.get("stage3_thermal", []) if x in feats]
        if s1:
            settings.append(("stage1_core", s1))
        if s1 and s2:
            settings.append(("stage2_core+decay", s1 + s2))
        if s1 and s2 and s3:
            settings.append(("stage3_all", s1 + s2 + s3))

    rows = []
    full_mae = {}
    for model_name in ("ridge", "rf"):
        for setting, subset in settings:
            Xtr = Xtr_full[subset]
            Xva = Xva_full[subset]
            if model_name == "ridge":
                model = Ridge(alpha=ridge_alpha).fit(Xtr, ytr)
                pred = model.predict(Xva)
            else:
                model = RandomForestRegressor(
                    n_estimators=n_estimators, random_state=rf_seed, n_jobs=-1, **rf_params
                ).fit(Xtr, ytr)
                pred = model.predict(Xva)
            mae = float(mean_absolute_error(yva, pred))
            rmse = float(np.sqrt(mean_squared_error(yva, pred)))
            r2 = float(r2_score(yva, pred))
            if setting == "full":
                full_mae[model_name] = mae
            rows.append({
                "model": model_name,
                "setting": setting,
                "n_features": len(subset),
                "MAE_pp": round(mae, 4),
                "RMSE_pp": round(rmse, 4),
                "R2": round(r2, 4),
                "delta_MAE_pp": None,  # 稍后填
            })
    df = pd.DataFrame(rows)
    for model_name in ("ridge", "rf"):
        m = df["model"] == model_name
        base = full_mae[model_name]
        df.loc[m, "delta_MAE_pp"] = (df.loc[m, "MAE_pp"] - base).round(4)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "features.yaml"))
    ap.add_argument("--features", default=str(PROJECT_ROOT / "outputs" / "features.csv"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs" / "baseline"))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-estimators", type=int, default=500)
    ap.add_argument("--fixed-rf", action="store_true",
                    help="跳过网格，直接用 quick 最优参数（depth=None, leaf=5, mf=1.0）")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--eval-test", action="store_true",
                    help="默认不评 test；只有最终定稿时才打开")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    train, val, test = load_splits(Path(args.features), cfg)
    print(f"train={len(train)} ({train['cell_id'].nunique()} cells)  "
          f"val={len(val)} ({val['cell_id'].nunique()} cells)  "
          f"test={len(test)} ({test['cell_id'].nunique()} cells)")

    Xtr, ytr, Xva, yva, Xte, yte = build_matrices(train, val, test, cfg)
    print("features:", cfg["features"])
    print(f"SOH range train={ytr.min():.2f}-{ytr.max():.2f}%  val={yva.min():.2f}-{yva.max():.2f}%")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ridge
    ridge = run_ridge(Xtr, ytr, Xva, yva, val["cell_id"], [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100])
    ridge_metrics = metrics_block(yva, ridge["pred"], val["cell_id"])
    print(f"Ridge alpha={ridge['alpha']}  val MAE={ridge_metrics['MAE_pp']:.4f} pp  "
          f"RMSE={ridge_metrics['RMSE_pp']:.4f}  R2={ridge_metrics['R2']:.4f}")
    coef = pd.DataFrame({"feature": cfg["features"], "coef": ridge["model"].coef_})
    coef.to_csv(out_dir / "ridge_coefficients.csv", index=False)

    # RF
    if args.fixed_rf:
        best_rf = {
            "params": {"max_depth": None, "min_samples_leaf": 5, "max_features": 1.0},
            "mae_mean": None, "mae_std": None, "maes": [],
        }
        all_rf = [{"params": best_rf["params"], "mae_mean": None, "mae_std": None, "maes": []}]
    else:
        best_rf, all_rf = run_rf_search(Xtr, ytr, Xva, yva, args.quick, seeds,
                                        n_estimators=args.n_estimators)
    rf_pred, rf_preds, rf_models = fit_rf_ensemble(
        Xtr, ytr, Xva, best_rf["params"], seeds, n_estimators=args.n_estimators)
    rf_metrics = metrics_block(yva, rf_pred, val["cell_id"])
    per_seed = []
    for seed, pred in zip(seeds, rf_preds):
        m = metrics_block(yva, pred, val["cell_id"])
        m["seed"] = seed
        per_seed.append(m)
    print(f"RF best={best_rf['params']}  val MAE={rf_metrics['MAE_pp']:.4f} pp  "
          f"RMSE={rf_metrics['RMSE_pp']:.4f}  R2={rf_metrics['R2']:.4f}")

    imp = np.mean([m.feature_importances_ for m in rf_models], axis=0)
    pd.DataFrame({"feature": cfg["features"], "importance": imp}) \
        .sort_values("importance", ascending=False) \
        .to_csv(out_dir / "rf_feature_importance.csv", index=False)

    # 保存 val 预测
    pred_df = pd.DataFrame({
        "cell_id": val["cell_id"].to_numpy(),
        "cycle_number": val["cycle_number"].to_numpy(),
        "cycle_index": val["cycle_index"].to_numpy(),
        "split": "val",
        "SOH_pct": yva,
        "pred_ridge": ridge["pred"],
        "pred_rf": rf_pred,
    })
    pred_df.to_csv(out_dir / "predictions_val.csv", index=False)

    # 指标表
    metric_rows = [
        {"model": "ridge", "seed": "deterministic", **ridge_metrics},
        *[{"model": "rf", **m} for m in per_seed],
        {"model": "rf_ensemble", "seed": "avg", **rf_metrics},
    ]
    pd.DataFrame(metric_rows).to_csv(out_dir / "metrics_val.csv", index=False)

    summary = {
        "config": str(args.config),
        "features": cfg["features"],
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_train_cells": int(train["cell_id"].nunique()),
        "n_val_cells": int(val["cell_id"].nunique()),
        "ridge": {"best_alpha": ridge["alpha"], "val": ridge_metrics},
        "rf": {
            "best_params": best_rf["params"],
            "n_estimators": args.n_estimators,
            "search": all_rf,
            "per_seed": per_seed,
            "val_ensemble": rf_metrics,
        },
    }
    with open(out_dir / "baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 消融
    if args.ablation:
        print("\nRunning feature ablation on val ...")
        abl = ablate(Xtr, ytr, Xva, yva, val["cell_id"], cfg,
                     ridge_alpha=ridge["alpha"], rf_params=best_rf["params"],
                     n_estimators=args.n_estimators)
        abl.to_csv(out_dir / "feature_ablation_val.csv", index=False)
        print(abl.sort_values(["model", "delta_MAE_pp"], ascending=[True, False]).to_string(index=False))

    # 最终 test（默认关闭）
    if args.eval_test:
        ridge_test = Ridge(alpha=ridge["alpha"]).fit(Xtr, ytr)
        pred_test_ridge = ridge_test.predict(Xte)
        pred_test_rf, _, _ = fit_rf_ensemble(
            Xtr, ytr, Xte, best_rf["params"], seeds, n_estimators=args.n_estimators)
        test_metrics = {
            "ridge": metrics_block(yte, pred_test_ridge, test["cell_id"]),
            "rf_ensemble": metrics_block(yte, pred_test_rf, test["cell_id"]),
        }
        pd.DataFrame({
            "cell_id": test["cell_id"].to_numpy(),
            "cycle_number": test["cycle_number"].to_numpy(),
            "cycle_index": test["cycle_index"].to_numpy(),
            "split": "test",
            "SOH_pct": yte,
            "pred_ridge": pred_test_ridge,
            "pred_rf": pred_test_rf,
        }).to_csv(out_dir / "predictions_test.csv", index=False)
        with open(out_dir / "metrics_test.json", "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, ensure_ascii=False, indent=2)
        print("test metrics:", json.dumps(test_metrics, ensure_ascii=False, indent=2))

    print("\nWrote:", out_dir)


if __name__ == "__main__":
    main()
