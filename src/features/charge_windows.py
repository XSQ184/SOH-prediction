# -*- coding: utf-8 -*-
"""MATR 充放电循环的窗口分段。

主窗口（与 README.md §3.1、PLAN.md §9.1 对齐）：
  - W_SUPP: 最后一轮充电中的最终补充充电段（通常是 1C CC-CV）
  - W_CV:   W_SUPP 内最后一个持续的 3.60 V 恒压段
  - W_V:    3.45–3.60 V 电压窗（默认在最终补充段内取）

关键约定：
  - 原始 ``time_in_s`` 单位实际是分钟；本模块内部保留分钟，特征输出时换秒。
  - 只用充电段；主放电段只用于确定“最后一个充电阶段”的位置。
  - 时间戳毛刺（负跳变）在这里剔除，不能直接对原始 time 做 diff。

Usage:
    python src/features/charge_windows.py --cells MATR_b1c0,MATR_b2c0
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(r"D:\Research\BatteryML\data\processed\MATR")

# 电流阈值（A）
CHARGE_MIN_A = 0.05      # 判定充电的阈值
CHARGE_EPS_A = 0.02      # 计算充电时间时包含 CV 尾部
IDLE_MAX_A = 0.05        # 判定静置的阈值
MIN_IDLE_SAMPLES = 5     # 至少 5 个采样点（约 25 s）才算一个 rest gap

# 窗口参数
BLOCK_MERGE_GAP_SAMPLES = 120  # 合并快充与补充段的间隔（约 10 min）
CV_HIGH_V = 3.595              # 平滑后判定“已在 3.60 V 平台”的阈值
CV_CROSS_V = 3.599             # 首次进入 CV 的电压阈值
MIN_CV_SAMPLES = 10
MIN_CV_SECONDS = 20.0
# 低 SOH 末期（b4c4/b4c31）CV 起始电流会降到 ~0.14 A；
# 若坚持 0.2 A 会整段丢掉 23–34% SOH 的真实数据，因此下限放到 0.05 A。
MIN_I0_A = 0.05
MIN_CV_HIGH_FRAC = 0.90


def find_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """返回布尔序列中连续 True 段的 [start, end) 列表。"""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(np.r_[False, m, False].astype(np.int8))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def merge_runs(runs: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    """把间隔不超过 max_gap 个采样点的连续段合并。"""
    if not runs:
        return []
    runs = sorted(runs)
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        if s - merged[-1][1] <= max_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(int(s), int(e)) for s, e in merged]


def repair_time_glitches(t: np.ndarray, max_iter: int = 5) -> tuple[np.ndarray, int, bool]:
    """剔除造成时间负跳变的采样点，再去除重复时间戳。

    返回 (keep_mask, n_dropped, ok)。ok=False 表示迭代后仍有负跳变。
    """
    keep = np.ones(t.size, dtype=bool)
    n_dropped = 0
    for _ in range(max_iter):
        kept_idx = np.where(keep)[0]
        if kept_idx.size < 2:
            break
        tt = t[keep]
        bad = np.where(np.diff(tt) < -1e-9)[0] + 1
        if bad.size == 0:
            break
        drop = kept_idx[bad]
        keep[drop] = False
        n_dropped += int(bad.size)

    # 重复时间戳会让插值/求导不稳定，保留第一个
    kept_idx = np.where(keep)[0]
    if kept_idx.size >= 2:
        tt = t[keep]
        dup = np.where(np.diff(tt) <= 0)[0] + 1
        if dup.size:
            keep[kept_idx[dup]] = False
            n_dropped += int(dup.size)

    tt = t[keep]
    ok = bool(tt.size >= 2 and np.all(np.diff(tt) > 0))
    return keep, n_dropped, ok


def clean_cycle(cycle: dict) -> dict | None:
    """取有限值、修复时间毛刺、插值温度 NaN，返回统一长度的数组。"""
    t = np.asarray(cycle.get("time_in_s", []), dtype=float).ravel()
    v = np.asarray(cycle.get("voltage_in_V", []), dtype=float).ravel()
    i = np.asarray(cycle.get("current_in_A", []), dtype=float).ravel()
    T_raw = np.asarray(cycle.get("temperature_in_C", []), dtype=float).ravel()

    n = min(t.size, v.size, i.size)
    if n < 50:
        return None
    t, v, i = t[:n], v[:n], i[:n]
    if T_raw.size >= n:
        T = T_raw[:n]
    else:
        T = np.full(n, np.nan, dtype=float)

    finite = np.isfinite(t) & np.isfinite(v) & np.isfinite(i)
    if finite.sum() < 50:
        return None
    t, v, i, T = t[finite], v[finite], i[finite], T[finite]

    keep, n_dropped, time_ok = repair_time_glitches(t)
    t, v, i, T = t[keep], v[keep], i[keep], T[keep]
    if t.size < 50:
        return None

    # 温度缺失用时间插值补；全缺失则保持 NaN
    good_t = np.isfinite(T)
    if good_t.sum() >= 2:
        T = np.interp(t, t[good_t], T[good_t])
    else:
        T = np.full_like(t, np.nan)

    return {
        "t": t,            # 分钟（原始存储单位）
        "v": v,
        "i": i,
        "T": T,
        "n_samples": int(t.size),
        "n_time_glitch_dropped": int(n_dropped),
        "time_repair_ok": bool(time_ok),
    }


def median_smooth(x: np.ndarray, window: int = 5) -> np.ndarray:
    """居中滚动中位数，用于抑制电压/温度的孤立尖刺（numpy 实现，避免逐循环 pandas 开销）。"""
    if x.size < 3:
        return x.copy()
    if window % 2 == 0:
        window += 1
    half = window // 2
    pad = np.pad(x, half, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, window)
    return np.median(win, axis=1)


def _charge_time_axis(t: np.ndarray, i: np.ndarray) -> np.ndarray:
    """累计“有效充电时间”（分钟）；只累加两端电流都 > CHARGE_EPS_A 的区间。"""
    if t.size < 2:
        return np.zeros_like(t)
    dt = np.diff(t)
    valid = (i[:-1] > CHARGE_EPS_A) & (i[1:] > CHARGE_EPS_A)
    inc = np.where(valid, dt, 0.0)
    return np.r_[0.0, np.cumsum(inc)]


def segment_cycle(cycle: dict) -> dict | None:
    """把一个循环切成最终充电阶段、CV 段和电压窗，返回索引与数组。

    返回 None 表示该循环没有可用的充放电结构。
    """
    arr = clean_cycle(cycle)
    if arr is None:
        return None

    t, v, i, T = arr["t"], arr["v"], arr["i"], arr["T"]
    pos_runs = find_runs(i > CHARGE_MIN_A)
    neg_runs = find_runs(i < -CHARGE_MIN_A)
    if not pos_runs or not neg_runs:
        return None

    # 主放电段：最长负电流段
    ms, me = max(neg_runs, key=lambda r: r[1] - r[0])
    pos_idx = np.where(i[:ms] > CHARGE_MIN_A)[0]
    if pos_idx.size == 0:
        return None
    charge_end = int(pos_idx[-1]) + 1

    pos_before = [(s, e) for s, e in pos_runs if s < ms and e <= charge_end]
    if not pos_before:
        return None

    # 完整充电块：把快充与补充段合并，用于 FST / dV_10s
    block = merge_runs(pos_before, BLOCK_MERGE_GAP_SAMPLES)[-1]
    block_start, block_end = int(block[0]), int(block[1])

    # 最后一个必须接到 charge_end 的持续 3.60 V 平台；接不上则视为无 CV
    v_smooth = median_smooth(v, 5)
    high_runs = [(s, e) for s, e in find_runs(v_smooth >= CV_HIGH_V) if s < charge_end]
    cv_run = None
    for s, e in high_runs:
        if e >= charge_end - 5:
            cv_run = (s, e)

    cv_start = None
    if cv_run is not None:
        s, e = cv_run
        cv_start = int(s)
        lo = max(0, cv_start - 3)
        hi = min(charge_end, cv_start + 4)
        hit = np.where(v[lo:hi] >= CV_CROSS_V)[0]
        if hit.size:
            cv_start = int(lo + hit[0])

    # 最终充电阶段的起点：CV 起点之前最后一个 >=5 点的静置段之后。
    # 必须在确定 cv_start 之后算，否则 CV 尾部电流跌破 0.05 A 产生的
    # 小静置段会把 phase_start 推到 CV 内部。
    idle_runs = find_runs(np.abs(i) <= IDLE_MAX_A)
    ref = cv_start if cv_start is not None else charge_end
    gaps = [(s, e) for s, e in idle_runs if e <= ref and (e - s) >= MIN_IDLE_SAMPLES]
    if gaps:
        phase_start = int(gaps[-1][1])
    else:
        containing = [(s, e) for s, e in pos_before if s < ref and e >= ref - 1]
        phase_start = int(containing[-1][0]) if containing else int(pos_before[-1][0])
    phase_start = int(max(0, min(phase_start, ref)))
    if phase_start >= charge_end:
        phase_start = int(pos_before[-1][0])

    # 最终 CC 平台起点：从 CV 起点向前扫描“电流近似恒定且 V<3.60”的区间
    cc_start = cv_start if cv_start is not None else charge_end
    i0 = float("nan")
    if cv_start is not None:
        cv_n = charge_end - cv_start
        cv_high_frac = float(np.mean(v[cv_start:charge_end] >= CV_HIGH_V)) if cv_n else 0.0
        # CV 起点电流：取前 3 点的最大值，避免把快速衰减的前几秒当中位数
        first = i[cv_start:min(cv_start + 3, charge_end)]
        i0 = float(np.max(first)) if first.size else float("nan")

        # 找包含 CV 起点的那个充电 run
        cc_runs = [(s2, e2) for s2, e2 in pos_before if s2 < cv_start and e2 >= cv_start - 1]
        if cc_runs:
            s2, e2 = cc_runs[-1]
            plateau_end = min(cv_start, e2)
            lo = max(int(s2), phase_start)
            if plateau_end > lo:
                seg = i[max(lo, plateau_end - 10):plateau_end]
                seg = seg[seg > CHARGE_EPS_A]
                i_plateau = float(np.median(seg)) if seg.size else i0
                if np.isfinite(i_plateau) and i_plateau > 0:
                    tol = max(0.03, 0.08 * i_plateau)
                    k = plateau_end - 1
                    while k >= lo:
                        if abs(i[k] - i_plateau) > tol or v[k] >= CV_CROSS_V:
                            break
                        k -= 1
                    cc_start = k + 1
                else:
                    cc_start = plateau_end
            else:
                cc_start = plateau_end
    cc_hi = cv_start if cv_start is not None else charge_end
    cc_start = int(max(phase_start, min(cc_start, cc_hi)))

    t_eff = _charge_time_axis(t, i)
    tct_s = float((t_eff[charge_end - 1] - t_eff[phase_start]) * 60.0)
    if cv_start is not None:
        cvct_s = float((t_eff[charge_end - 1] - t_eff[cv_start]) * 60.0)
        ccct_s = float((t_eff[cv_start] - t_eff[cc_start]) * 60.0)
        cv_high_frac = float(np.mean(v[cv_start:charge_end] >= CV_HIGH_V))
        cv_n = int(charge_end - cv_start)
    else:
        cvct_s = float("nan")
        ccct_s = float("nan")
        cv_high_frac = 0.0
        cv_n = 0

    cv_window_ok = bool(
        cv_start is not None
        and cv_n >= MIN_CV_SAMPLES
        and cvct_s >= MIN_CV_SECONDS
        and np.isfinite(i0)
        and i0 >= MIN_I0_A
        and cv_high_frac >= MIN_CV_HIGH_FRAC
    )

    v_win = (v[phase_start:charge_end] >= 3.45) & (v[phase_start:charge_end] <= 3.60)
    v_window_ok = bool(v_win.sum() >= 5)

    return {
        **arr,
        "pos_runs": pos_runs,
        "neg_runs": neg_runs,
        "main_discharge": (int(ms), int(me)),
        "charge_start": int(phase_start),
        "charge_end": int(charge_end),
        "block_start": int(block_start),
        "block_end": int(block_end),
        "cv_start": None if cv_start is None else int(cv_start),
        "cc_start": int(cc_start),
        "t_eff": t_eff,
        "tct_s": tct_s,
        "ccct_s": ccct_s,
        "cvct_s": cvct_s,
        "cvct_ratio": (cvct_s / tct_s) if (tct_s and tct_s > 0 and np.isfinite(cvct_s)) else float("nan"),
        "i0": i0,
        "cv_n_samples": cv_n,
        "cv_high_frac": cv_high_frac,
        "cv_window_ok": cv_window_ok,
        "v_window_ok": v_window_ok,
    }


def window_summary(seg: dict) -> dict:
    """提取窗口层面的诊断字段（供 smoke test / JSON 使用）。"""
    return {
        "n_samples": seg["n_samples"],
        "n_time_glitch_dropped": seg["n_time_glitch_dropped"],
        "time_repair_ok": seg["time_repair_ok"],
        "charge_start": seg["charge_start"],
        "charge_end": seg["charge_end"],
        "cv_start": seg["cv_start"],
        "cc_start": seg["cc_start"],
        "block_start": seg["block_start"],
        "block_end": seg["block_end"],
        "tct_s": seg["tct_s"],
        "ccct_s": seg["ccct_s"],
        "cvct_s": seg["cvct_s"],
        "i0": seg["i0"],
        "cv_n_samples": seg["cv_n_samples"],
        "cv_high_frac": seg["cv_high_frac"],
        "cv_window_ok": seg["cv_window_ok"],
        "v_window_ok": seg["v_window_ok"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--cells", default="MATR_b1c0,MATR_b2c0,MATR_b3c0,MATR_b4c0,MATR_b4c4")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "logs" / "charge_windows_smoke.json"))
    ap.add_argument("--limit-cycles", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.data_root)
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    result = {}
    for cell in cells:
        path = root / f"{cell}.pkl"
        if not path.exists():
            raise FileNotFoundError(path)
        with open(path, "rb") as f:
            data = pickle.load(f)
        cycles = data["cycle_data"]
        rows = []
        for idx, c in enumerate(cycles):
            if args.limit_cycles and idx >= args.limit_cycles:
                break
            seg = segment_cycle(c)
            row = {"cycle_number": int(c.get("cycle_number", -1)), "cycle_index": idx}
            if seg is None:
                row.update({"valid": False})
            else:
                row.update({"valid": True, **window_summary(seg)})
            rows.append(row)
        ok = sum(1 for r in rows if r.get("valid") and r.get("cv_window_ok"))
        result[cell] = {
            "n_cycles": len(rows),
            "cv_window_ok": ok,
            "cv_window_rate": round(ok / max(len(rows), 1), 4),
            "rows": rows,
        }
        print(f"{cell:14s} cycles={len(rows):5d} cv_ok={ok:5d} ({ok/max(len(rows),1):.1%})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("Wrote:", out)


if __name__ == "__main__":
    main()
