# -*- coding: utf-8 -*-
"""从 MATR 循环中提取候选健康特征（HI）。

只用充电阶段 V/I/T/时间，不读取同循环放电容量、Qdlin/Vdlin、SOH 或未来循环。
标签和 split 只用于合并/分析，不作为特征计算输入。

输出一行一个 ``(cell_id, cycle_index)``，包含：
  - 19 个候选 HI（README §3.2 的 16 个 + PLAN §9.2 的 t50/auc_y/beta）
  - 窗口有效性（cv_window_ok / v_window_ok / feature_valid）
  - 标签与 split（仅供 EDA/建模筛选，不参与特征计算）

Usage:
    python src/features/hi_extract.py --cells MATR_b1c0,MATR_b2c0 --limit-cycles 50
    python src/features/hi_extract.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# 允许直接 `python src/features/hi_extract.py` 时导入同目录模块
sys.path.insert(0, str(Path(__file__).resolve().parent))
from charge_windows import median_smooth, segment_cycle  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(r"D:\Research\BatteryML\data\processed\MATR")
DEFAULT_LABELS = Path(r"D:\Research\batteryml_soh\soh_labels.csv")
DEFAULT_QUALITY = Path(r"D:\Research\batteryml_soh\quality_flags.csv")
DEFAULT_SPLIT = PROJECT_ROOT / "outputs" / "split.json"

FEATURE_COLS = [
    # 时间
    "CCCT", "CVCT", "FST", "TCT", "CVCT_ratio",
    # 电流
    "tau_CV", "I50", "t10", "dI0", "I350_ratio",
    # 电压
    "dVdt_345_360", "dV_10s",
    # 温度
    "dT_CV", "T_mean", "T_max", "dTdt_max",
    # PLAN §9.2 的 CV 形状增量候选
    "t50", "auc_y", "beta",
]

WINDOW_COLS = [
    "structure_valid", "cv_window_ok", "v_window_ok",
    "n_samples", "n_time_glitch_dropped", "time_repair_ok",
    "charge_start", "charge_end", "cv_start", "cc_start",
    "i0", "cv_n_samples", "cv_high_frac",
]

LABEL_COLS = ["cell_id", "cycle_index", "SOH", "SOH_pct", "label_valid"]
QC_COLS = [
    "cell_id", "cycle_number", "model_eligible", "duration_outlier",
    "time_glitch", "soh_local_outlier", "qc_ratio_outlier",
]


def _cross_time(t: np.ndarray, y: np.ndarray, target: float) -> float:
    """线性插值 y 首次降到 target 的时间（要求 y 总体递减）。"""
    idx = np.where(y <= target)[0]
    if idx.size == 0:
        return float("nan")
    k = int(idx[0])
    if k == 0:
        return float(t[0])
    y0, y1 = y[k - 1], y[k]
    if not np.isfinite(y0) or not np.isfinite(y1) or y1 == y0:
        return float(t[k])
    return float(t[k - 1] + (target - y0) * (t[k] - t[k - 1]) / (y1 - y0))


def _ratio_at_voltage(v: np.ndarray, i: np.ndarray, start: int, end: int,
                      target_v: float, i0: float) -> float:
    """在 [start,end) 内插值 V=target_v 处的电流并除以 I0。"""
    if not np.isfinite(i0) or i0 <= 0 or start >= end:
        return float("nan")
    if v[start] > target_v:
        return float("nan")
    idx = np.where(v[start:end] >= target_v)[0]
    if idx.size == 0:
        return float("nan")
    k = start + int(idx[0])
    if k <= start:
        return float(i[k] / i0)
    v0, v1 = v[k - 1], v[k]
    if not np.isfinite(v0) or not np.isfinite(v1) or v1 == v0:
        return float(i[k] / i0)
    cur = i[k - 1] + (target_v - v0) * (i[k] - i[k - 1]) / (v1 - v0)
    return float(cur / i0)


def extract_features(seg: dict) -> dict:
    """从 segment_cycle 的输出计算 19 个候选 HI 与有效性标记。"""
    t, v, i, T = seg["t"], seg["v"], seg["i"], seg["T"]
    ps, ce = seg["charge_start"], seg["charge_end"]
    cv = seg["cv_start"]
    cc = seg["cc_start"]
    b0, b1 = seg["block_start"], seg["block_end"]
    t_eff = seg["t_eff"]
    i0 = seg["i0"]
    tct_s = seg["tct_s"]
    ccct_s = seg["ccct_s"]
    cvct_s = seg["cvct_s"]
    cvct_ratio = seg["cvct_ratio"]

    out = {k: float("nan") for k in FEATURE_COLS}
    out["CCCT"] = ccct_s
    out["CVCT"] = cvct_s
    out["TCT"] = tct_s
    out["CVCT_ratio"] = cvct_ratio

    # ---- FST: 3.45 → 3.55 V 的充电时间（只在最终补充段内，避免快充/补充段重复穿越） ----
    if v[ps] <= 3.45:
        i55 = np.where(v[ps:ce] >= 3.55)[0]
        if i55.size:
            k55 = ps + int(i55[0])
            i45 = np.where(v[ps:k55] >= 3.45)[0]
            if i45.size:
                k45 = ps + int(i45[0])
                out["FST"] = float((t_eff[k55] - t_eff[k45]) * 60.0)

    # ---- dVdt_345_360: 3.45–3.60 V 窗口内 V–t 斜率 ----
    if ce - ps >= 5:
        m = (v[ps:ce] >= 3.45) & (v[ps:ce] <= 3.60) & (i[ps:ce] > 0.02)
        if m.sum() >= 5 and (v[ps:ce][m].max() - v[ps:ce][m].min()) >= 0.02:
            ts = (t[ps:ce][m] - t[ps]) * 60.0
            out["dVdt_345_360"] = float(np.polyfit(ts, v[ps:ce][m], 1)[0])

    # ---- dV_10s: 电流首次 >0.5 A 后 10 s 的电压升幅（完整充电块） ----
    if b1 - b0 >= 3:
        above = np.where(i[b0:b1] > 0.5)[0]
        if above.size:
            k = b0 + int(above[0])
            t1 = t[k] + 10.0 / 60.0
            if t1 <= t[b1 - 1]:
                v1 = float(np.interp(t1, t[k:b1], v[k:b1]))
                out["dV_10s"] = v1 - float(v[k])

    # ---- I350_ratio: V=3.50 V 处电流 / I0（最终补充段） ----
    out["I350_ratio"] = _ratio_at_voltage(v, i, ps, ce, 3.50, i0)

    # ---- CV 段特征 ----
    if cv is not None and ce - cv >= 5 and np.isfinite(i0) and i0 > 0:
        cv_t = (t[cv:ce] - t[cv]) * 60.0
        cv_y = i[cv:ce] / i0
        if cv_t[-1] > 0:
            u = cv_t / cv_t[-1]
            out["I50"] = float(np.interp(0.5, u, cv_y))
            out["t50"] = _cross_time(cv_t, cv_y, 0.5)
            out["t10"] = _cross_time(cv_t, cv_y, 0.1)
            out["auc_y"] = float(np.trapz(cv_y, u))

            # tau_CV: log(y) ~ t，y∈[0.15,0.9]
            sel = (cv_y >= 0.15) & (cv_y <= 0.90) & (cv_t > 0)
            if sel.sum() >= 5:
                slope = np.polyfit(cv_t[sel], np.log(cv_y[sel]), 1)[0]
                if slope < 0:
                    out["tau_CV"] = float(-1.0 / slope)

            # dI0: 初始归一化电流衰减率
            sel = (cv_y >= 0.90) & (cv_y <= 1.05)
            if sel.sum() < 3:
                k = max(3, int(0.10 * cv_t.size))
                sel = np.zeros_like(cv_y, dtype=bool)
                sel[:min(k, cv_y.size)] = True
            if sel.sum() >= 3:
                slope = np.polyfit(cv_t[sel], cv_y[sel], 1)[0]
                if slope < 0:
                    out["dI0"] = float(-slope)

            # beta: 拉伸指数 log(-log y) ~ log t，y∈[0.05,0.95]
            sel = (cv_y >= 0.05) & (cv_y <= 0.95) & (cv_t > 0)
            if sel.sum() >= 5:
                yv = cv_y[sel]
                tv = cv_t[sel]
                lny = np.log(-np.log(yv))
                lnt = np.log(tv)
                good = np.isfinite(lny) & np.isfinite(lnt)
                if good.sum() >= 5:
                    out["beta"] = float(np.polyfit(lnt[good], lny[good], 1)[0])

        # dT_CV: CV 段温升
        out["dT_CV"] = float(T[ce - 1] - T[cv])

    # ---- 温度特征（最终补充段） ----
    if ce - ps >= 5:
        Tp = T[ps:ce]
        out["T_mean"] = float(np.nanmean(Tp))
        out["T_max"] = float(np.nanmax(Tp))
        tp = (t[ps:ce] - t[ps]) * 60.0
        if tp.size >= 5 and np.all(np.diff(tp) > 0):
            Ts = median_smooth(Tp, 5)
            # 重采样到 5 s 均匀网格再求导，避免个别微小 dt 把梯度放大成尖刺
            grid = np.arange(0.0, tp[-1] + 1e-9, 5.0)
            if grid.size >= 3:
                Tg = np.interp(grid, tp, Ts)
                vmax = float(np.nanmax(np.gradient(Tg, grid)))
                # 物理上限保护：>1 °C/s 视为毛刺，置 NaN
                out["dTdt_max"] = vmax if np.isfinite(vmax) and vmax <= 1.0 else float("nan")

    n_ok = int(sum(np.isfinite(out[k]) for k in FEATURE_COLS))
    out["n_features_nonnull"] = n_ok
    out["feature_valid"] = bool(seg["cv_window_ok"] and n_ok >= 8)

    # 窗口元数据
    out.update({
        "structure_valid": True,
        "cv_window_ok": bool(seg["cv_window_ok"]),
        "v_window_ok": bool(seg["v_window_ok"]),
        "n_samples": int(seg["n_samples"]),
        "n_time_glitch_dropped": int(seg["n_time_glitch_dropped"]),
        "time_repair_ok": bool(seg["time_repair_ok"]),
        "charge_start": int(ps),
        "charge_end": int(ce),
        "cv_start": -1 if cv is None else int(cv),
        "cc_start": int(cc),
        "i0": float(i0),
        "cv_n_samples": int(seg["cv_n_samples"]),
        "cv_high_frac": float(seg["cv_high_frac"]),
    })
    return out


def _empty_row(cell_id: str, cycle_number: int, cycle_index: int) -> dict:
    row = {
        "cell_id": cell_id,
        "cycle_number": int(cycle_number),
        "cycle_index": int(cycle_index),
        "structure_valid": False,
        "cv_window_ok": False,
        "v_window_ok": False,
        "n_samples": 0,
        "n_time_glitch_dropped": 0,
        "time_repair_ok": False,
        "charge_start": -1,
        "charge_end": -1,
        "cv_start": -1,
        "cc_start": -1,
        "i0": float("nan"),
        "cv_n_samples": 0,
        "cv_high_frac": float("nan"),
        "n_features_nonnull": 0,
        "feature_valid": False,
    }
    for k in FEATURE_COLS:
        row[k] = float("nan")
    return row


def process_cell(task: tuple[str, str, int]) -> list[dict]:
    """处理一个电芯；返回逐循环特征行。"""
    path_str, cell_id, limit_cycles = task
    path = Path(path_str)
    with open(path, "rb") as f:
        data = pickle.load(f)
    rows = []
    for idx, c in enumerate(data.get("cycle_data", [])):
        if limit_cycles and idx >= limit_cycles:
            break
        cn = int(c.get("cycle_number", -1))
        seg = segment_cycle(c)
        if seg is None:
            rows.append(_empty_row(cell_id, cn, idx))
        else:
            row = extract_features(seg)
            row.update({"cell_id": cell_id, "cycle_number": cn, "cycle_index": idx})
            rows.append(row)
    return rows


def _cell_to_split(split_path: Path) -> dict[str, str]:
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    out = {}
    for name in ("train", "val", "test"):
        for c in split.get(name, []):
            out[c] = name
    return out


def _feature_coverage(df: pd.DataFrame, cols: list[str]) -> dict:
    n = len(df)
    cov = {}
    for c in cols:
        ok = int(df[c].notna().sum())
        cov[c] = {"nonnull": ok, "frac": round(ok / max(n, 1), 4)}
    return cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--quality", default=str(DEFAULT_QUALITY))
    ap.add_argument("--split", default=str(DEFAULT_SPLIT))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "features.csv"))
    ap.add_argument("--summary-out", default=str(PROJECT_ROOT / "outputs" / "logs" / "hi_extract_summary.json"))
    ap.add_argument("--cells", default=None,
                    help="逗号分隔电芯；默认取 split.json 的全部电芯")
    ap.add_argument("--limit-cycles", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    split_map = _cell_to_split(Path(args.split))

    if args.cells:
        cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    else:
        cells = sorted(split_map)
    missing = [c for c in cells if not (data_root / f"{c}.pkl").exists()]
    if missing:
        raise FileNotFoundError(f"Missing pkl files: {missing[:5]} (+{max(0, len(missing)-5)} more)")

    tasks = [(str(data_root / f"{c}.pkl"), c, args.limit_cycles) for c in cells]
    t_start = time.time()
    all_rows = []

    if args.workers <= 1:
        for task in tasks:
            t0 = time.time()
            rows = process_cell(task)
            all_rows.extend(rows)
            ok = sum(1 for r in rows if r["cv_window_ok"])
            print(f"{task[1]:14s} cycles={len(rows):5d} cv_ok={ok:5d} "
                  f"({ok/max(len(rows),1):.1%}) {time.time()-t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            future_to_cell = {ex.submit(process_cell, task): task[1] for task in tasks}
            for fut in as_completed(future_to_cell):
                cell = future_to_cell[fut]
                t0 = time.time()
                rows = fut.result()
                all_rows.extend(rows)
                ok = sum(1 for r in rows if r["cv_window_ok"])
                print(f"{cell:14s} cycles={len(rows):5d} cv_ok={ok:5d} "
                      f"({ok/max(len(rows),1):.1%}) done@{time.time()-t_start:.0f}s", flush=True)

    feat = pd.DataFrame(all_rows)

    # 合并标签（只用 cycle_index，避免重复 cycle_number 的歧义）
    labels = pd.read_csv(args.labels, low_memory=False)
    labels = labels[[c for c in LABEL_COLS if c in labels.columns]].copy()
    feat = feat.merge(labels, on=["cell_id", "cycle_index"], how="left")

    # 合并质检标记。quality_flags.csv 没有 cycle_index，按 (cell_id, cycle_number) 合并；
    # 重复 cycle_number 的行是无效标签，后续用 label_valid 强制置 model_eligible=False。
    qpath = Path(args.quality)
    if qpath.exists():
        qc = pd.read_csv(qpath, low_memory=False)
        qc = qc[[c for c in QC_COLS if c in qc.columns]].copy()
        qc = qc.drop_duplicates(subset=["cell_id", "cycle_number"], keep="first")
        feat = feat.merge(qc, on=["cell_id", "cycle_number"], how="left")
        if "model_eligible" in feat.columns and "label_valid" in feat.columns:
            feat["model_eligible"] = (
                feat["model_eligible"].fillna(False).astype(bool)
                & feat["label_valid"].fillna(False).astype(bool)
            )
        for c in ["duration_outlier", "time_glitch", "soh_local_outlier", "qc_ratio_outlier"]:
            if c in feat.columns:
                feat[c] = feat[c].fillna(False).astype(bool)

    feat["split"] = feat["cell_id"].map(split_map)
    feat["batch"] = feat["cell_id"].str.extract(r"MATR_(b\d)")[0]

    # 列顺序：标识/标签/质量 -> 窗口 -> 特征
    front = ["cell_id", "batch", "cycle_number", "cycle_index", "split"]
    label_cols = [c for c in ["SOH", "SOH_pct", "label_valid", "model_eligible",
                              "duration_outlier", "time_glitch", "soh_local_outlier",
                              "qc_ratio_outlier"] if c in feat.columns]
    cols = front + label_cols + WINDOW_COLS + ["n_features_nonnull", "feature_valid"] + FEATURE_COLS
    feat = feat[[c for c in cols if c in feat.columns]]
    feat = feat.sort_values(["cell_id", "cycle_number"]).reset_index(drop=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    feat.to_csv(out, index=False, float_format="%.6g")
    print(f"\nWrote {out}  rows={len(feat)}  cells={feat['cell_id'].nunique()}  "
          f"elapsed={time.time()-t_start:.1f}s")

    # 汇总
    summary = {
        "n_cells": int(feat["cell_id"].nunique()),
        "n_cycles": int(len(feat)),
        "structure_valid": int(feat["structure_valid"].sum()),
        "cv_window_ok": int(feat["cv_window_ok"].sum()),
        "v_window_ok": int(feat["v_window_ok"].sum()),
        "feature_valid": int(feat["feature_valid"].sum()),
        "n_time_glitch_cycles": int((feat["n_time_glitch_dropped"] > 0).sum()),
        "n_time_glitch_dropped_total": int(feat["n_time_glitch_dropped"].sum()),
        "feature_coverage": _feature_coverage(feat, FEATURE_COLS),
        "feature_coverage_by_split": {
            s: _feature_coverage(g, FEATURE_COLS) for s, g in feat.groupby("split")
        },
        "cv_window_ok_by_split": {
            s: {"n": int(len(g)), "cv_ok": int(g["cv_window_ok"].sum()),
                "frac": round(float(g["cv_window_ok"].mean()), 4)}
            for s, g in feat.groupby("split")
        },
    }
    sout = Path(args.summary_out)
    sout.parent.mkdir(parents=True, exist_ok=True)
    with open(sout, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: summary[k] for k in
                      ["n_cells", "n_cycles", "structure_valid", "cv_window_ok",
                       "feature_valid", "n_time_glitch_cycles"]},
                     ensure_ascii=False, indent=2))
    print("Wrote:", sout)


if __name__ == "__main__":
    main()
