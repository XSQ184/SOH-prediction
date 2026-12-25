# -*- coding: utf-8 -*-
"""抽取每个循环 3.60 V CV 段的归一化电流序列，供 100→30 双时序模型使用。

每个电芯保存一个 npz：
  cycle_number [n]
  cycle_index  [n]
  seq          [n, 64] float32   # I/I0 在 u∈[0,1] 上等间隔重采样
  mask         [n, 64] uint8     # 1 有效 / 0 无效

Usage:
    python src/features/cv_sequence_extract.py --cells MATR_b1c0,MATR_b2c0 --limit-cycles 50
    python src/features/cv_sequence_extract.py --workers 4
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from charge_windows import segment_cycle  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(r"D:\Research\BatteryML\data\processed\MATR")
SEQ_LEN = 64


def _resample_cv(seg: dict, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
    """把 CV 段 I/I0 重采样到固定长度；无效返回全 0 + mask 0。"""
    seq = np.zeros(seq_len, dtype=np.float32)
    mask = np.zeros(seq_len, dtype=np.uint8)
    if not seg or seg.get("cv_start") is None:
        return seq, mask
    t, i = seg["t"], seg["i"]
    cv, ce = seg["cv_start"], seg["charge_end"]
    i0 = seg.get("i0", np.nan)
    if cv is None or ce - cv < 5 or not np.isfinite(i0) or i0 <= 0:
        return seq, mask
    tt = t[cv:ce] - t[cv]
    if tt[-1] <= 0:
        return seq, mask
    u = tt / tt[-1]
    y = i[cv:ce] / i0
    grid = np.linspace(0.0, 1.0, seq_len)
    good = np.isfinite(u) & np.isfinite(y)
    if good.sum() < 5:
        return seq, mask
    seq = np.interp(grid, u[good], y[good]).astype(np.float32)
    seq = np.clip(seq, 0.0, 1.2)
    mask[:] = 1
    return seq, mask


def process_cell(task: tuple[str, str, int, str]) -> tuple[str, dict]:
    path_str, cell_id, limit_cycles, out_dir = task
    with open(path_str, "rb") as f:
        data = pickle.load(f)
    cycles = data.get("cycle_data", [])
    n = len(cycles) if not limit_cycles else min(len(cycles), limit_cycles)
    seqs = np.zeros((n, SEQ_LEN), dtype=np.float32)
    masks = np.zeros((n, SEQ_LEN), dtype=np.uint8)
    cycle_numbers = np.zeros(n, dtype=np.int64)
    cycle_indices = np.arange(n, dtype=np.int64)
    n_ok = 0
    for idx in range(n):
        c = cycles[idx]
        cycle_numbers[idx] = int(c.get("cycle_number", -1))
        seg = segment_cycle(c)
        s, m = _resample_cv(seg)
        seqs[idx] = s
        masks[idx] = m
        n_ok += int(m.sum() > 0)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"{cell_id}.npz",
        cycle_number=cycle_numbers,
        cycle_index=cycle_indices,
        seq=seqs,
        mask=masks,
    )
    return cell_id, {"n_cycles": int(n), "cv_ok": int(n_ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs" / "cv_sequences"))
    ap.add_argument("--summary-out", default=str(PROJECT_ROOT / "outputs" / "logs" / "cv_sequence_summary.json"))
    ap.add_argument("--cells", default=None)
    ap.add_argument("--limit-cycles", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    root = Path(args.data_root)
    if args.cells:
        cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    else:
        cells = sorted(p.stem for p in root.glob("MATR_*.pkl"))
    tasks = [(str(root / f"{c}.pkl"), c, args.limit_cycles, args.out_dir) for c in cells]

    t0 = time.time()
    summary = {}
    if args.workers <= 1:
        for task in tasks:
            cid, info = process_cell(task)
            summary[cid] = info
            print(f"{cid:14s} cycles={info['n_cycles']:5d} cv_ok={info['cv_ok']:5d}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_cell, task): task[1] for task in tasks}
            for fut in as_completed(futs):
                cid, info = fut.result()
                summary[cid] = info
                print(f"{cid:14s} cycles={info['n_cycles']:5d} cv_ok={info['cv_ok']:5d} "
                      f"done@{time.time()-t0:.0f}s", flush=True)

    total = sum(v["n_cycles"] for v in summary.values())
    ok = sum(v["cv_ok"] for v in summary.values())
    out = {
        "n_cells": len(summary),
        "n_cycles": total,
        "cv_ok": ok,
        "cv_rate": round(ok / max(total, 1), 4),
        "seq_len": SEQ_LEN,
        "per_cell": summary,
    }
    sp = Path(args.summary_out)
    sp.parent.mkdir(parents=True, exist_ok=True)
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ["n_cells", "n_cycles", "cv_ok", "cv_rate", "seq_len"]},
                     ensure_ascii=False, indent=2))
    print("Wrote", args.out_dir)
    print("Wrote", sp)


if __name__ == "__main__":
    main()
