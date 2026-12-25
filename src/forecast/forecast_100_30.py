# -*- coding: utf-8 -*-
"""100→30 双时序因果预测（补充实验）。

输入：过去 100 个循环的
  (a) 10 维 HI 序列（慢时间）
  (b) 每个循环 3.60 V CV 段 I/I0 序列（快时间，64 点 + mask）
标签：未来 30 个循环的 SOH。
模型：CV 1D-CNN + HI MLP → 融合 → 因果 TCN → 时间注意力 → 30 步。
只用过去/当前，不使用未来；沿用冻结的 battery-level split，只重新开窗。

Usage:
    python src/forecast/forecast_100_30.py --quick
    python src/forecast/forecast_100_30.py
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATS = ["CCCT", "CVCT", "TCT", "CVCT_ratio", "t50", "I50", "auc_y", "beta", "dT_CV", "dTdt_max"]
LOG_FEATS = {"CCCT", "CVCT", "TCT", "t50", "auc_y", "beta"}
HIST = 100
HORIZON = 30
SEQ_LEN = 64


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data
def load_cells(features_csv: Path, seq_dir: Path):
    feat = pd.read_csv(features_csv, low_memory=False)
    for c in ["cv_window_ok", "model_eligible", "label_valid"]:
        feat[c] = feat[c].fillna(False).astype(bool)
    cells = {}
    for cell, g in feat.groupby("cell_id"):
        g = g[g["cv_window_ok"] & g["model_eligible"] & g["label_valid"]].sort_values("cycle_number")
        if len(g) < HIST + HORIZON:
            continue
        path = seq_dir / f"{cell}.npz"
        if not path.exists():
            continue
        d = np.load(path)
        ci = g["cycle_index"].to_numpy()
        if ci.max() >= len(d["seq"]):
            continue
        cells[cell] = {
            "split": g["split"].iloc[0],
            "cyc": g["cycle_number"].to_numpy(),
            "hi": g[FEATS].to_numpy(dtype=np.float32),
            "soh": g["SOH_pct"].to_numpy(dtype=np.float32),
            "seq": d["seq"][ci].astype(np.float32),
            "mask": d["mask"][ci].astype(np.float32),
        }
    return cells


def fit_scaler(cells):
    """中位数/均值/标准差只用 train 拟合；中位数用于原始尺度缺失填补。"""
    raw = np.concatenate([c["hi"] for c in cells.values() if c["split"] == "train"], axis=0)
    med = np.nanmedian(raw, axis=0)
    rows = raw.copy()
    for j in range(rows.shape[1]):
        bad = ~np.isfinite(rows[:, j])
        if bad.any():
            rows[bad, j] = med[j]
    for j, f in enumerate(FEATS):
        if f in LOG_FEATS:
            rows[:, j] = np.log1p(np.clip(rows[:, j], 0, None))
    mean = rows.mean(axis=0)
    std = rows.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32), med.astype(np.float32)


def scale_hi(hi, mean, std, med):
    x = hi.copy()
    for j in range(x.shape[1]):
        bad = ~np.isfinite(x[:, j])
        if bad.any():
            x[bad, j] = med[j]
    for j, f in enumerate(FEATS):
        if f in LOG_FEATS:
            x[:, j] = np.log1p(np.clip(x[:, j], 0, None))
    return ((x - mean) / std).astype(np.float32)


def build_windows(cells, mean, std, med, stride_train=10, stride_eval=10):
    windows = []
    data = {}
    for cell, c in cells.items():
        hi = scale_hi(c["hi"], mean, std, med)
        data[cell] = {"hi": hi, "seq": c["seq"], "mask": c["mask"], "soh": c["soh"],
                      "cyc": c["cyc"], "split": c["split"]}
        n = len(c["soh"])
        stride = stride_train if c["split"] == "train" else stride_eval
        for s in range(0, n - HIST - HORIZON + 1, stride):
            windows.append((cell, s, c["split"]))
    return data, windows


class WindowDataset(Dataset):
    def __init__(self, data, windows):
        self.data = data
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        cell, s, _ = self.windows[i]
        d = self.data[cell]
        hi = d["hi"][s:s + HIST]
        cv = d["seq"][s:s + HIST]
        mask = d["mask"][s:s + HIST]
        y = d["soh"][s + HIST:s + HIST + HORIZON]
        last = np.float32(d["soh"][s + HIST - 1])
        anchor = int(d["cyc"][s + HIST - 1])
        return (torch.from_numpy(hi), torch.from_numpy(cv), torch.from_numpy(mask),
                torch.from_numpy(y), torch.tensor(last), cell, anchor)


# ---------------------------------------------------------------- model
class CausalConv1d(nn.Module):
    def __init__(self, c_in, c_out, k=3, d=1):
        super().__init__()
        self.pad = d * (k - 1)
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=d)

    def forward(self, x):
        x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class ResBlock(nn.Module):
    def __init__(self, c, d, dropout=0.1):
        super().__init__()
        self.conv1 = CausalConv1d(c, c, 3, d)
        self.conv2 = CausalConv1d(c, c, 3, d)
        self.norm1 = nn.LayerNorm(c)
        self.norm2 = nn.LayerNorm(c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B,C,T]
        h = self.conv1(x).transpose(1, 2)
        h = self.drop(F.gelu(self.norm1(h))).transpose(1, 2)
        h = self.conv2(h).transpose(1, 2)
        h = self.drop(F.gelu(self.norm2(h))).transpose(1, 2)
        return x + h


class DualBranchTCN(nn.Module):
    def __init__(self, c=64, dropout=0.1):
        super().__init__()
        self.slow = nn.Sequential(
            nn.Linear(10, c), nn.GELU(), nn.LayerNorm(c),
            nn.Linear(c, c), nn.GELU(),
        )
        self.fast = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.GELU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.GELU(),
        )
        self.fast_proj = nn.Linear(32, c)
        # attention-gated fusion：每个循环学习快/慢分支的权重
        self.gate = nn.Linear(2 * c, c)
        self.fuse = nn.Sequential(
            nn.Linear(c, c), nn.LayerNorm(c), nn.GELU(), nn.Dropout(dropout),
        )
        # 5 层因果 TCN，dilations 1/2/4/8/16，感受野 125（PPT 第 78 页）
        self.tcn = nn.Sequential(
            ResBlock(c, 1, dropout), ResBlock(c, 2, dropout), ResBlock(c, 4, dropout),
            ResBlock(c, 8, dropout), ResBlock(c, 16, dropout),
        )
        # cycle-wise multi-head attention（4 heads）
        self.attn = nn.MultiheadAttention(c, num_heads=4, batch_first=True, dropout=dropout)
        # 当前 SOH 由最后一轮 10 维 HI 估计（合法输入；不使用 anchor 真实标签）
        self.anchor = nn.Sequential(
            nn.Linear(10, c), nn.GELU(), nn.LayerNorm(c), nn.Linear(c, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * c, c), nn.GELU(), nn.Dropout(dropout), nn.Linear(c, HORIZON),
        )

    def forward(self, hi, cv, mask):
        # hi: [B,100,10], cv: [B,100,64], mask: [B,100,64]
        B, T, _ = hi.shape
        slow = self.slow(hi.reshape(B * T, -1)).reshape(B, T, -1)
        fast_in = cv.reshape(B * T, 1, SEQ_LEN)
        m = mask.reshape(B * T, 1, SEQ_LEN)
        h = self.fast(fast_in)
        h = (h * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)  # [B*T,32]
        fast = self.fast_proj(h).reshape(B, T, -1)
        gate = torch.sigmoid(self.gate(torch.cat([slow, fast], dim=-1)))
        z = gate * slow + (1.0 - gate) * fast                  # 门控融合
        z = self.fuse(z)                                       # [B,T,C]
        z = z.transpose(1, 2)                                  # [B,C,T]
        z = self.tcn(z)
        z = z.transpose(1, 2)                                  # [B,T,C]
        last = z[:, -1, :]
        ctx, _ = self.attn(last.unsqueeze(1), z, z, need_weights=False)
        ctx = ctx.squeeze(1)                                   # [B,C]
        anchor = self.anchor(hi[:, -1, :])                     # [B,1] 从最后一轮 HI 估计当前 SOH
        delta = self.head(torch.cat([ctx, last], dim=-1))      # [B,30] 未来增量
        out = anchor + delta
        return out, anchor


# ---------------------------------------------------------------- metrics
def metric_block(y, p):
    e = p - y
    return {
        "MAE_pp": float(np.mean(np.abs(e))),
        "RMSE_pp": float(np.sqrt(np.mean(e ** 2))),
        "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
        "bias_pp": float(np.mean(e)),
        "n_windows": int(y.shape[0]),
        "n_values": int(y.size),
    }


def predict(model, loader, device="cpu"):
    model.eval()
    ys, ps, lasts, cells, anchors = [], [], [], [], []
    with torch.no_grad():
        for hi, cv, mask, y, last, cell, anchor in loader:
            # anchor 由历史 HI/CV 估计；不使用 anchor 时刻的真实 SOH
            out, _ = model(hi, cv, mask)
            out = out.cpu().numpy()
            ys.append(y.numpy())
            ps.append(out)
            lasts.append(last.numpy())
            cells.extend(cell)
            anchors.extend(anchor.tolist())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(lasts), cells, anchors


# ---------------------------------------------------------------- baselines
def run_persistence(y, last):
    return np.repeat(last[:, None], HORIZON, axis=1)


def run_ridge(train_loader, val_loader, test_loader):
    def flatten(loader):
        X, Y, L, C, A = [], [], [], [], []
        for hi, cv, mask, y, last, cell, anchor in loader:
            X.append(hi.numpy().reshape(len(hi), -1))
            Y.append(y.numpy())
            L.append(last.numpy())
            C.extend(cell)
            A.extend(anchor.tolist())
        return np.concatenate(X), np.concatenate(Y), np.concatenate(L), C, A

    Xtr, Ytr, _, _, _ = flatten(train_loader)
    Xva, Yva, Lva, Cva, Ava = flatten(val_loader)
    Xte, Yte, Lte, Cte, Ate = flatten(test_loader)
    best = None
    for alpha in [0.1, 1.0, 10.0]:
        m = Ridge(alpha=alpha).fit(Xtr, Ytr)
        mae = mean_absolute_error(Yva.ravel(), m.predict(Xva).ravel())
        if best is None or mae < best["mae"]:
            best = {"alpha": alpha, "mae": mae, "model": m}
    m = best["model"]
    return (m.predict(Xva), m.predict(Xte), best["alpha"],
            (Yva, Lva, Cva, Ava), (Yte, Lte, Cte, Ate))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(PROJECT_ROOT / "outputs" / "features.csv"))
    ap.add_argument("--seq-dir", default=str(PROJECT_ROOT / "outputs" / "cv_sequences"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs" / "forecast_100_30"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stride-train", type=int, default=10)
    ap.add_argument("--stride-eval", type=int, default=10)
    ap.add_argument("--max-cells", type=int, default=0, help="quick smoke: limit cells")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device("cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = load_cells(Path(args.features), Path(args.seq_dir))
    if args.max_cells:
        keep = sorted(cells)[:args.max_cells]
        cells = {k: cells[k] for k in keep}
    print(f"cells={len(cells)}; splits=", {s: sum(1 for c in cells.values() if c["split"] == s)
                                          for s in ["train", "val", "test"]})
    mean, std, med = fit_scaler(cells)
    data, windows = build_windows(cells, mean, std, med, args.stride_train, args.stride_eval)
    splits = {s: [w for w in windows if w[2] == s] for s in ["train", "val", "test"]}
    print("windows:", {s: len(v) for s, v in splits.items()})
    if args.quick:
        for s in splits:
            splits[s] = splits[s][: max(1, len(splits[s]) // 5)]
        args.epochs = min(args.epochs, 3)
        print("quick windows:", {s: len(v) for s, v in splits.items()})

    loaders = {
        s: DataLoader(WindowDataset(data, splits[s]), batch_size=args.batch_size,
                      shuffle=(s == "train"), num_workers=0)
        for s in splits
    }

    model = DualBranchTCN(dropout=args.dropout).to(device)
    # 绝对 SOH 预测：把输出 bias 初始化到 train SOH 均值，避免从 0 开始学
    train_soh_mean = float(np.mean(np.concatenate(
        [c["soh"] for c in cells.values() if c["split"] == "train"])))
    with torch.no_grad():
        model.anchor[-1].bias.fill_(train_soh_mean)  # anchor 从 train 均值起步
        model.head[-1].bias.fill_(0.0)            # delta 从 0 起步
    print(f"train SOH mean = {train_soh_mean:.2f} (anchor bias init)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    loss_fn = nn.HuberLoss(delta=1.0)
    best = {"mae": float("inf"), "epoch": -1, "state": None}
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for hi, cv, mask, y, last, _, _ in loaders["train"]:
            hi, cv, mask, y = hi.to(device), cv.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            out, anchor = model(hi, cv, mask)
            loss = loss_fn(out, y) + 0.5 * loss_fn(anchor.squeeze(1), last.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        yv, pv, _, _, _ = predict(model, loaders["val"], device)
        val_mae = float(np.mean(np.abs(pv - yv)))
        sched.step(val_mae)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_MAE": val_mae})
        print(f"epoch {epoch:02d}  train_loss={total/max(n,1):.4f}  val_MAE={val_mae:.4f} pp  "
              f"lr={opt.param_groups[0]['lr']:.2e}  {time.time()-t0:.0f}s", flush=True)
        if val_mae < best["mae"]:
            best = {"mae": val_mae, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= 8:
            print("early stop at", epoch)
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    print("best val MAE", best["mae"], "epoch", best["epoch"])

    yv, pv, lv, cv_cells, av = predict(model, loaders["val"], device)
    yt, pt, lt, ct_cells, at = predict(model, loaders["test"], device)
    # persistence & ridge
    persist_v = run_persistence(yv, lv)
    persist_t = run_persistence(yt, lt)
    ridge_v, ridge_t, ridge_alpha, _, _ = run_ridge(loaders["train"], loaders["val"], loaders["test"])

    def save_pred(path, y, p, last, cells_, anchors, model_name):
        rows = []
        for i, (cell, anchor) in enumerate(zip(cells_, anchors)):
            for h in range(HORIZON):
                rows.append({"model": model_name, "cell_id": cell, "anchor_cycle": anchor,
                             "horizon": h + 1, "SOH_true": y[i, h], "SOH_pred": p[i, h]})
        pd.DataFrame(rows).to_csv(path, index=False)

    save_pred(out_dir / "predictions_val_dual.csv", yv, pv, lv, cv_cells, av, "dual")
    save_pred(out_dir / "predictions_test_dual.csv", yt, pt, lt, ct_cells, at, "dual")

    metrics = []
    for split, y, p in [("val", yv, pv), ("test", yt, pt)]:
        metrics.append({"split": split, "model": "dual", **metric_block(y, p)})
        metrics.append({"split": split, "model": "persistence",
                        **metric_block(y, persist_v if split == "val" else persist_t)})
        metrics.append({"split": split, "model": "ridge",
                        **metric_block(y, ridge_v if split == "val" else ridge_t)})
    mdf = pd.DataFrame(metrics)
    mdf.to_csv(out_dir / "metrics_100_30.csv", index=False)
    print(mdf.round(4).to_string(index=False))

    # per horizon (dual)
    rows = []
    for split, y, p in [("val", yv, pv), ("test", yt, pt)]:
        for h in range(HORIZON):
            rows.append({"split": split, "horizon": h + 1,
                         **metric_block(y[:, [h]], p[:, [h]])})
    pd.DataFrame(rows).to_csv(out_dir / "metrics_100_30_per_horizon.csv", index=False)

    cfg = {
        "task": "100->30 SOH forecasting (supplementary)",
        "history": HIST, "horizon": HORIZON, "seq_len": SEQ_LEN,
        "features": FEATS,
        "split": "frozen battery-level split; windows only",
        "windows": {s: len(v) for s, v in splits.items()},
        "loss": "Huber(delta=1.0) on 30-step SOH + 0.5 * Huber(anchor, last history SOH)",
        "anchor_head": "predicted from history; no true anchor SOH input at inference",
        "persistence_baseline": "uses last observed SOH; reference only, not the proposed model",
        "optimizer": "AdamW", "learning_rate": args.lr, "weight_decay": 1e-4,
        "batch_size": args.batch_size, "epochs": args.epochs,
        "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)",
        "early_stopping_patience": 8,
        "dropout": args.dropout,
        "checkpoint_selection": "best val MAE",
        "seed": args.seed,
        "ridge_alpha": ridge_alpha,
        "best_val_MAE": best["mae"],
        "best_epoch": best["epoch"],
        "environment": {"torch": torch.__version__, "device": "cpu (sm_120 unsupported)"},
        "history_log": history,
    }
    (out_dir / "run_config_100_30.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", out_dir)


if __name__ == "__main__":
    main()
