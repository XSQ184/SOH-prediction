# -*- coding: utf-8 -*-
"""第 87 页交付物检查：文件、行数、哈希、覆盖率、预测与 notebook。

Usage（在仓库根目录执行；脚本按自身位置定位仓库，解压到任意路径均可运行）:
    python scripts/check_deliverables.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = Path(r"D:\Research\batteryml_soh")  # 原始标签目录；包内 outputs/soh_labels.csv 优先
FEATS = ["CCCT", "CVCT", "TCT", "CVCT_ratio", "t50", "I50", "auc_y", "beta", "dT_CV", "dTdt_max"]
RESULTS = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # 1) 必需文件
    files = [
        ROOT / "README.md", ROOT / "requirements.txt",
        ROOT / "configs" / "features.yaml", ROOT / "configs" / "training_protocol.yaml",
        ROOT / "outputs" / "soh_labels.csv.gz", ROOT / "outputs" / "manifest.json",
        ROOT / "outputs" / "split.json", ROOT / "outputs" / "split.sha256",
        ROOT / "outputs" / "features.csv",
        ROOT / "outputs" / "baseline" / "metrics_final.csv",
        ROOT / "outputs" / "baseline" / "predictions_test.csv",
        ROOT / "outputs" / "baseline" / "feature_ablation_val.csv",
        ROOT / "outputs" / "baseline" / "run_config.json",
        ROOT / "outputs" / "predictions.csv", ROOT / "outputs" / "metrics.csv",
        ROOT / "outputs" / "metrics_per_cell.csv",
        ROOT / "outputs" / "metrics_by_soh_bin.csv",
        ROOT / "outputs" / "metrics_by_batch.csv",
        ROOT / "outputs" / "logs" / "failure_analysis.md",
        ROOT / "outputs" / "logs" / "eda_notes.md",
        ROOT / "notebooks" / "01_eda.ipynb",
    ]
    missing = [str(p) for p in files if not p.exists()]
    check("required files exist", not missing, f"missing: {missing[:5]}" if missing else f"{len(files)} files")

    # 2) 标签（包内 outputs/soh_labels.csv 优先，缺失时回退到原始目录）
    labels_path = ROOT / "outputs" / "soh_labels.csv"
    if not labels_path.exists():
        labels_path = EXT / "soh_labels.csv"
    if labels_path.exists():
        labels = pd.read_csv(labels_path, low_memory=False)
        check("labels rows == 154,231", len(labels) == 154231, f"rows={len(labels)}")
        check("labels valid == 154,227", int(labels["label_valid"].sum()) == 154227,
              f"valid={int(labels['label_valid'].sum())}")
        check("labels cells == 180", labels["cell_id"].nunique() == 180,
              f"cells={labels['cell_id'].nunique()}")
        manifest = json.loads((ROOT / "outputs" / "manifest.json").read_text(encoding="utf-8"))
        digest = sha256(labels_path)
        check("labels SHA256 matches manifest", digest == manifest.get("sha256_csv"), digest[:16])
    else:
        check("labels file exists", False, str(labels_path))

    # 3) split
    split_path = ROOT / "outputs" / "split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    check("split counts 105/39/36",
          split["counts"] == {"train": 105, "val": 39, "test": 36},
          str(split["counts"]))
    sets = [set(split[k]) for k in ("train", "val", "test")]
    check("split no overlap", not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]))
    check("split union 180", len(sets[0] | sets[1] | sets[2]) == 180)
    expected = (ROOT / "outputs" / "split.sha256").read_text(encoding="utf-8").strip()
    check("split SHA256 matches", sha256(split_path) == expected, expected[:16])

    # 4) 特征
    feat = pd.read_csv(ROOT / "outputs" / "features.csv", low_memory=False)
    check("features rows == 154,231", len(feat) == 154231, f"rows={len(feat)}")
    check("features cells == 180", feat["cell_id"].nunique() == 180)
    usable = feat[feat["cv_window_ok"].fillna(False).astype(bool)
                  & feat["model_eligible"].fillna(False).astype(bool)
                  & feat["label_valid"].fillna(False).astype(bool)]
    cov = {s: float(usable[usable["split"] == s][FEATS].notna().all(axis=1).mean())
           for s in ("train", "val", "test")}
    check("10-dim coverage >= 99% on all splits", all(v >= 0.99 for v in cov.values()),
          ", ".join(f"{k}:{v:.2%}" for k, v in cov.items()))

    # 5) 预测
    pred = pd.read_csv(ROOT / "outputs" / "predictions.csv", low_memory=False)
    test = pred[pred["split"] == "test"]
    check("test predictions rows == 29,602", len(test) == 29602, f"rows={len(test)}")
    check("test cells == 36", test["cell_id"].nunique() == 36)
    check("no NaN in pred_rf", test["pred_rf"].notna().all())
    mae = float(np.mean(np.abs(test["pred_rf"] - test["SOH_pct"])))
    check("test RF MAE ≈ 0.339 pp", abs(mae - 0.3389) < 0.01, f"MAE={mae:.4f}")

    # 6) 消融
    abl = pd.read_csv(ROOT / "outputs" / "baseline" / "feature_ablation_val.csv")
    check("ablation has full row", (abl["setting"] == "full").any())
    check("ablation has Ridge/RF columns",
          {"ridge_MAE_pp", "rf_MAE_pp"}.issubset(abl.columns))
    check("ablation >= 15 settings", len(abl) >= 15, f"rows={len(abl)}")

    # 7) EDA notebook
    nb = nbformat.read(ROOT / "notebooks" / "01_eda.ipynb", as_version=4)
    errors = sum(1 for c in nb.cells for o in c.get("outputs", []) if o.get("output_type") == "error")
    outputs = sum(len(c.get("outputs", [])) for c in nb.cells)
    check("EDA notebook executed with 0 errors", errors == 0 and outputs > 0,
          f"cells={len(nb.cells)}, outputs={outputs}, errors={errors}")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    if n_fail:
        print("FAILED checks:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  - {name}: {detail}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
