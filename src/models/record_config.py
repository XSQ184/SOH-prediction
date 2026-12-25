# -*- coding: utf-8 -*-
"""把 PPT 第 83 页要求的配置项落盘为 run_config.json / training_config.md。

读取 baseline_summary.json（实际选中的 alpha / RF 参数 / seeds），
再补充环境版本、数据哈希、样本数和 PPT83 检查表。

Usage:
    python src/models/record_config.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "none (repository has no commit yet)"


def main():
    cfg_path = PROJECT_ROOT / "configs" / "features.yaml"
    proto_path = PROJECT_ROOT / "configs" / "training_protocol.yaml"
    summary_path = PROJECT_ROOT / "outputs" / "baseline" / "baseline_summary.json"
    out_json = PROJECT_ROOT / "outputs" / "baseline" / "run_config.json"
    out_md = PROJECT_ROOT / "outputs" / "baseline" / "training_config.md"

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None

    ridge_alpha = None
    rf_params = None
    seeds = None
    n_estimators = 300
    if summary:
        ridge_alpha = summary.get("ridge", {}).get("best_alpha")
        rf_params = summary.get("rf", {}).get("best_params")
        n_estimators = int(summary.get("rf", {}).get("n_estimators", 300))
        seeds = [m.get("seed") for m in summary.get("rf", {}).get("per_seed", [])]

    features_csv = PROJECT_ROOT / "outputs" / "features.csv"
    split_json = PROJECT_ROOT / "outputs" / "split.json"
    labels_manifest = PROJECT_ROOT / "outputs" / "manifest.json"

    record = {
        "experiment": "soh_ridge_rf_baseline",
        "created": datetime.now().isoformat(timespec="seconds"),
        "ppt_page": 83,
        "git_commit": git_commit(),
        "task": proto["task"],
        "data": {
            **proto["data"],
            "features_sha256": sha256(features_csv) if features_csv.exists() else None,
            "split_sha256": sha256(split_json) if split_json.exists() else None,
            "labels_manifest": json.loads(labels_manifest.read_text(encoding="utf-8"))
            if labels_manifest.exists() else None,
        },
        "features": {
            "list": cfg["features"],
            "log1p": cfg.get("log1p", []),
            "standardize": cfg.get("standardize", True),
            "fit_scope": "train_only",
            "missing_strategy": cfg.get("missing_strategy", "train_median"),
        },
        "sample_counts": {
            "n_train": summary.get("n_train") if summary else None,
            "n_val": summary.get("n_val") if summary else None,
            "n_train_cells": summary.get("n_train_cells") if summary else None,
            "n_val_cells": summary.get("n_val_cells") if summary else None,
        },
        "models": {
            "ridge": {
                "role": "linear public baseline",
                "loss": "squared_error + alpha * L2",
                "solver": "auto (SVD/Cholesky)",
                "alpha_grid": proto["models"]["ridge"]["alpha_grid"],
                "selected_alpha": ridge_alpha,
                "random_seed": "deterministic",
                "optimizer": None,
                "learning_rate": None,
                "batch_size": None,
                "epochs": None,
                "scheduler": None,
                "early_stopping": None,
                "dropout": None,
                "checkpoint_selection": "min val MAE over alpha grid",
            },
            "rf": {
                "role": "nonlinear public baseline",
                "criterion": "squared_error",
                "n_estimators": n_estimators,
                "search_space": {
                    "max_depth": proto["models"]["rf"]["max_depth_grid"],
                    "min_samples_leaf": proto["models"]["rf"]["min_samples_leaf_grid"],
                    "max_features": proto["models"]["rf"]["max_features_grid"],
                },
                "selected_params": rf_params,
                "seeds": seeds,
                "n_jobs": -1,
                "optimizer": None,
                "learning_rate": None,
                "batch_size": None,
                "epochs": None,
                "scheduler": None,
                "early_stopping": None,
                "dropout": None,
                "checkpoint_selection": "min mean val MAE over grid; 3-seed prediction average",
            },
        },
        "evaluation": proto["evaluation"],
        "ppt83_checklist": {
            "random_seed": {"ridge": "deterministic", "rf": seeds},
            "optimizer": {"ridge": "N/A (closed-form)", "rf": "N/A (no gradient training)"},
            "learning_rate": {"ridge": "N/A", "rf": "N/A"},
            "batch_size": {"ridge": "N/A (full train)", "rf": "N/A (bootstrap)"},
            "epochs": {"ridge": "N/A", "rf": "N/A"},
            "scheduler": {"ridge": "N/A", "rf": "N/A"},
            "early_stopping": {
                "ridge": "N/A; alpha selected by val MAE",
                "rf": "N/A; grid selected by val MAE",
            },
            "dropout": {"ridge": "N/A", "rf": "N/A"},
            "checkpoint_selection": {
                "ridge": "selected_alpha",
                "rf": "selected_params + 3-seed average",
            },
            "loss_function": {
                "ridge": "squared_error + alpha*L2",
                "rf": "squared_error (MSE criterion)",
            },
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "pyyaml": yaml.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "future_nn_pinn_placeholders": proto.get("future_nn_pinn_placeholders", {}),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    # 便于直接贴进报告的 Markdown 表
    lines = [
        "# 训练配置记录（PPT 第 83 页）",
        "",
        f"- 生成时间：{record['created']}",
        f"- git commit：`{record['git_commit']}`",
        f"- 特征：{', '.join(cfg['features'])}",
        f"- train/val：{record['sample_counts']['n_train']} / {record['sample_counts']['n_val']} 行；"
        f"{record['sample_counts']['n_train_cells']} / {record['sample_counts']['n_val_cells']} 电芯",
        "",
        "| PPT 83 配置项 | Ridge | Random Forest |",
        "|---|---|---|",
        f"| Random seed | deterministic | {seeds} |",
        "| Optimizer | N/A（闭式解） | N/A（无梯度训练） |",
        "| Learning rate | N/A | N/A |",
        "| Batch size | N/A（全量 train） | N/A（bootstrap） |",
        "| Epochs | N/A | N/A |",
        "| Scheduler | N/A | N/A |",
        "| Early stopping | N/A；val MAE 选 alpha | N/A；val MAE 选网格 |",
        "| Dropout | N/A | N/A |",
        f"| Checkpoint selection | alpha={ridge_alpha} | {rf_params} + 3 seeds 平均 |",
        "| 损失函数 | MSE + alpha·L2 | MSE criterion |",
        "",
        "## 补充记录",
        f"- Ridge alpha 网格：{proto['models']['ridge']['alpha_grid']}",
        f"- RF 搜索空间：max_depth={proto['models']['rf']['max_depth_grid']}, "
        f"min_samples_leaf={proto['models']['rf']['min_samples_leaf_grid']}, "
        f"max_features={proto['models']['rf']['max_features_grid']}",
        f"- 样本过滤：`{proto['data']['sample_filter']}`",
        f"- split：battery-level，train/val/test = 105/39/36 电芯；test 只评一次",
        f"- 环境：Python {sys.version.split()[0]}, numpy {np.__version__}, "
        f"pandas {pd.__version__}, sklearn {sklearn.__version__}",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")

    print("Wrote", out_json)
    print("Wrote", out_md)
    print(json.dumps({k: record[k] for k in ["git_commit", "sample_counts"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
