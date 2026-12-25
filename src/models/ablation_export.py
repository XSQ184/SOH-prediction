# -*- coding: utf-8 -*-
"""合并 Ridge / RF 的 val 消融结果为一张正式表。

RF 部分复用 feature_ablation_val_fast.csv（100 树、1 seed，full 与各变体同口径）；
Ridge 部分在此重算（alpha=1e-5，与主基线一致）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import build_matrices, load_config, load_splits  # noqa: E402

ROOT = Path(r"D:\SOH")
cfg = load_config(ROOT / "configs" / "features.yaml")
train, val, test = load_splits(ROOT / "outputs" / "features.csv", cfg)
Xtr, ytr, Xva, yva, Xte, yte = build_matrices(train, val, test, cfg)
feats = cfg["features"]
cats = cfg.get("categories", {})

settings = [("full", feats), ("core4", ["CCCT", "CVCT", "TCT", "dT_CV"]),
            ("core4+decay", ["CCCT", "CVCT", "TCT", "dT_CV", "t50", "I50", "auc_y", "beta"])]
for f in feats:
    settings.append((f"minus_{f}", [x for x in feats if x != f]))
for name, members in cats.items():
    settings.append((f"minus_category_{name}", [x for x in feats if x not in members]))

rows = []
for setting, sub in settings:
    m = Ridge(alpha=1e-5).fit(Xtr[sub], ytr)
    pred = m.predict(Xva[sub])
    rows.append({
        "setting": setting,
        "n_features": len(sub),
        "ridge_MAE_pp": mean_absolute_error(yva, pred),
        "ridge_RMSE_pp": np.sqrt(mean_squared_error(yva, pred)),
        "ridge_R2": r2_score(yva, pred),
    })
ridge = pd.DataFrame(rows)

rf_path = ROOT / "outputs" / "baseline" / "feature_ablation_val_fast.csv"
rf = pd.read_csv(rf_path).rename(columns={
    "MAE_pp": "rf_MAE_pp", "RMSE_pp": "rf_RMSE_pp", "R2": "rf_R2",
    "n_features": "n_features_rf",
})

out = ridge.merge(rf.drop(columns=["n_features_rf"]), on="setting", how="outer")
out = out.sort_values("setting").reset_index(drop=True)
for model in ["ridge", "rf"]:
    base = out.loc[out["setting"] == "full", f"{model}_MAE_pp"].iloc[0]
    out[f"{model}_delta_MAE_pp"] = (out[f"{model}_MAE_pp"] - base).round(4)
out = out[["setting", "n_features", "ridge_MAE_pp", "ridge_RMSE_pp", "ridge_R2",
           "ridge_delta_MAE_pp", "rf_MAE_pp", "rf_RMSE_pp", "rf_R2", "rf_delta_MAE_pp"]]
out.to_csv(ROOT / "outputs" / "baseline" / "feature_ablation_val.csv", index=False)
print(out.round(4).to_string(index=False))
print("Wrote", ROOT / "outputs" / "baseline" / "feature_ablation_val.csv")
