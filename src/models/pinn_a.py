# -*- coding: utf-8 -*-
"""PINN-A：轨迹物理约束的 cycle-level SOH 估计（PLAN §12.2 / §22.3）。

用法（在项目根目录运行）:
    python src/models/pinn_a.py --config configs/pinn_a.yaml --seed 42 --ablation A0

数据：outputs/features.csv（已含 10 维 HI、SOH 标签、split 列），无需原始 MATR pkl。
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ABLATIONS = {
    "A0": {},
    "A1": {"lambda_mono": 0.0},
    "A2": {"lambda_smooth": 0.0},
    "A3": {"lambda_ode": 0.0},
    "A4": {"lambda_range": 0.0, "lambda_init": 0.0},
    "A5": {"lambda_mono": 0.0, "lambda_smooth": 0.0, "lambda_ode": 0.0,
           "lambda_range": 0.0, "lambda_init": 0.0},
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_features(path: Path, cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    for col in cfg["data"]["filter"]:
        df = df[df[col].fillna(False).astype(bool)]
    df = df[df["split"].isin(["train", "val", "test"])].copy()
    return df


def prepare_splits(df: pd.DataFrame, cfg: dict):
    feats = cfg["features"]["names"]
    logs = set(cfg["features"]["log1p"])
    med = df[df["split"] == "train"][feats].median()

    def transform(sub: pd.DataFrame) -> pd.DataFrame:
        X = sub[feats].fillna(med).copy()
        for c in logs:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    xtr = transform(df[df["split"] == "train"])
    scaler = StandardScaler().fit(xtr)

    out = {}
    for sp in ("train", "val", "test"):
        sub = (df[df["split"] == sp]
               .sort_values(["cell_id", "cycle_number"])
               .reset_index(drop=True))
        X = transform(sub)
        if len(X):
            Xs = scaler.transform(X).astype(np.float32)
        else:
            Xs = np.zeros((0, len(feats)), dtype=np.float32)
        out[sp] = (sub, Xs)
    return out, scaler, med, feats


def compute_sigma_fade(train_df: pd.DataFrame) -> float:
    vals = []
    for _, g in train_df.groupby("cell_id"):
        g = g.sort_values("cycle_number")
        k = g["cycle_number"].to_numpy(dtype=float)
        s = g["SOH"].to_numpy(dtype=float)
        dk = np.diff(k)
        ds = np.diff(s)
        m = dk == 1
        if m.any():
            vals.append(np.abs(ds[m] / dk[m]))
    if not vals:
        return 1e-4
    return float(np.median(np.concatenate(vals)))


def make_chunks(sub: pd.DataFrame, Xs: np.ndarray, chunk_len: int, stride: int):
    """把一个 split 的电芯行切成连续 chunk（不跨电芯）。"""
    chunks = []
    groups = sub.groupby("cell_id", sort=False).indices
    soh = sub["SOH"].to_numpy(dtype=np.float32)
    cyc = sub["cycle_number"].to_numpy(dtype=np.float32)
    for _, pos in groups.items():
        pos = np.asarray(pos)
        n = len(pos)
        if n <= chunk_len:
            starts = [0]
        else:
            starts = list(range(0, n - chunk_len + 1, stride))
            if starts[-1] != n - chunk_len:
                starts.append(n - chunk_len)
        for st in starts:
            p = pos[st:st + chunk_len]
            x = Xs[p]
            y = soh[p]
            k = cyc[p]
            m = np.ones(len(p), dtype=np.float32)
            if len(p) < chunk_len:
                pad = chunk_len - len(p)
                x = np.pad(x, ((0, pad), (0, 0)))
                y = np.pad(y, (0, pad))
                k = np.pad(k, (0, pad), constant_values=-1e6)
                m = np.pad(m, (0, pad))
            chunks.append((x, y, k, m))
    return chunks


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class PINNA(nn.Module):
    def __init__(self, in_dim: int, hidden, dropout: float, sigma_fade: float):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden[0]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden[1], hidden[2]), nn.GELU(),
        )
        self.soh_head = nn.Linear(hidden[2], 1)
        self.rate_head = nn.Linear(hidden[2], 1)
        self.register_buffer("sigma_fade", torch.tensor(sigma_fade))

    def forward(self, x: torch.Tensor):
        z = self.mlp(x)                                   # [B,T,H]
        soh = 0.5 + 0.55 * torch.sigmoid(self.soh_head(z).squeeze(-1))
        rate = F.softplus(self.rate_head(z).squeeze(-1)) * self.sigma_fade
        return soh, rate


def physics_losses(soh, rate, cycle, mask, eps, sigma):
    """PLAN §22.3 的数值稳定版：各项归一化到 O(1)，避免 ODE 项压倒数据项。

    - mono:  relu(ΔSOH/ε - 1)^2        （用 ε 归一化，d≲ε 时不惩罚）
    - smooth: (二阶差分/σ_fade)^2       （用 σ_fade 归一化）
    - ode:   Huber(clip((ΔSOH/Δk + r)/σ_fade, -10, 10)) （限幅，抑制协议切换的极端差分）
    """
    k = cycle[:, 1:] - cycle[:, :-1]
    d = soh[:, 1:] - soh[:, :-1]
    r = rate[:, :-1]
    m1 = (mask[:, 1:] * mask[:, :-1]) > 0
    dk1 = (k == 1) & m1
    l_mono = (torch.relu(d / eps - 1.0)[dk1] ** 2).mean() if dk1.any() else soh.new_tensor(0.0)

    k2 = cycle[:, 2:] - 2 * cycle[:, 1:-1] + cycle[:, :-2]
    dd = soh[:, 2:] - 2 * soh[:, 1:-1] + soh[:, :-2]
    m2 = (mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2]) > 0
    ok2 = (k[:, :-1] == 1) & (k[:, 1:] == 1) & m2
    l_smooth = ((dd / sigma) ** 2)[ok2].mean() if ok2.any() else soh.new_tensor(0.0)

    ok3 = (k <= 5) & m1
    res = (d / k.clamp(min=1) + r) / sigma
    l_ode = (F.huber_loss(torch.clamp(res[ok3], -10.0, 10.0), torch.zeros_like(res[ok3]))
             if ok3.any() else soh.new_tensor(0.0))

    mm = mask > 0
    l_range = ((torch.relu(soh - 1.05) ** 2 + torch.relu(0.5 - soh) ** 2)[mm].mean()
               if mm.any() else soh.new_tensor(0.0))
    return l_mono, l_smooth, l_ode, l_range


# --------------------------------------------------------------------------- #
# evaluation helpers
# --------------------------------------------------------------------------- #
def predict_rows(model: nn.Module, X: np.ndarray, device) -> np.ndarray:
    """行级推理（T=1），返回 SOH 小数预测。"""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 16384):
            xb = torch.from_numpy(X[i:i + 16384]).unsqueeze(1).to(device)
            soh, _ = model(xb)
            preds.append(soh.squeeze(1).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([], dtype=np.float32)


def metrics_block(sub: pd.DataFrame, pred: np.ndarray) -> dict:
    y = sub["SOH_pct"].to_numpy(dtype=float)
    p = pred * 100.0
    per_cell = []
    tmp = sub[["cell_id"]].copy()
    tmp["err"] = np.abs(p - y)
    for _, g in tmp.groupby("cell_id"):
        per_cell.append(g["err"].mean())
    per_cell = np.asarray(per_cell)
    return {
        "MAE_pp": float(mean_absolute_error(y, p)),
        "RMSE_pp": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
        "MAE_macro_pp": float(per_cell.mean()) if len(per_cell) else float("nan"),
        "worst_cell_MAE_pp": float(per_cell.max()) if len(per_cell) else float("nan"),
        "n_samples": int(len(y)),
        "n_cells": int(sub["cell_id"].nunique()),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pinn_a.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ablation", default="A0", choices=sorted(ABLATIONS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--features", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--ramp", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--lambda-mono", type=float, default=None)
    ap.add_argument("--lambda-smooth", type=float, default=None)
    ap.add_argument("--lambda-ode", type=float, default=None)
    ap.add_argument("--lambda-range", type=float, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    set_seed(seed)

    data_path = Path(args.features or cfg["data"]["features"])
    if not data_path.exists():
        raise SystemExit(f"features not found: {data_path} (run from project root or pass --features)")

    out_dir = Path(args.out or cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_features(data_path, cfg)
    if args.max_cells:
        keep = set()
        for sp in ("train", "val", "test"):
            cells = df[df["split"] == sp]["cell_id"].unique()[: args.max_cells]
            keep.update(map(str, cells))
        df = df[df["cell_id"].isin(keep)].copy()

    splits, scaler, med, feats = prepare_splits(df, cfg)
    train_sub, train_x = splits["train"]
    val_sub, val_x = splits["val"]
    test_sub, test_x = splits["test"]

    sigma = compute_sigma_fade(train_sub)
    physics = dict(cfg["physics"])
    physics.update(ABLATIONS[args.ablation])
    if args.lambda_mono is not None:
        physics["lambda_mono"] = args.lambda_mono
    if args.lambda_smooth is not None:
        physics["lambda_smooth"] = args.lambda_smooth
    if args.lambda_ode is not None:
        physics["lambda_ode"] = args.lambda_ode
    if args.lambda_range is not None:
        physics["lambda_range"] = args.lambda_range
    if args.warmup is not None:
        physics["warmup_epochs"] = args.warmup
    if args.ramp is not None:
        physics["ramp_epochs"] = args.ramp
    physics["sigma_fade"] = sigma
    eps = float(physics["eps_mono"])
    ratio = float(physics.get("ratio", 0.1))   # 物理项总贡献目标：数据项的 10%

    tr_cfg = cfg["training"]
    epochs = int(args.epochs or tr_cfg["epochs"])
    chunk_len = int(tr_cfg["chunk_len"])
    stride = int(tr_cfg["stride"])
    batch_size = int(tr_cfg["batch_size"])
    warmup = int(physics["warmup_epochs"])
    ramp = int(physics["ramp_epochs"])
    patience = int(args.patience if args.patience is not None else tr_cfg["patience"])

    chunks = make_chunks(train_sub, train_x, chunk_len, stride)
    xs, ys, ks, ms = zip(*chunks)
    ds = TensorDataset(
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(ys)),
        torch.from_numpy(np.stack(ks)),
        torch.from_numpy(np.stack(ms)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = PINNA(len(feats), tuple(cfg["model"]["hidden"]), float(cfg["model"]["dropout"]), sigma).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(),
                            lr=float(tr_cfg["lr"]),
                            weight_decay=float(tr_cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)

    def phys_weight(epoch: int) -> float:
        if epoch <= warmup:
            return 0.0
        return min(1.0, (epoch - warmup) / max(1, ramp))

    best = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history = []
    lam_eff = {"mono": 0.0, "smooth": 0.0, "ode": 0.0, "range": 0.0}
    lam_scales = {}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss = 0.0
        n_batch = 0
        n_nonfinite = 0
        acc = {"l_data": 0.0, "l_mono": 0.0, "l_smooth": 0.0, "l_ode": 0.0, "l_range": 0.0}
        w = phys_weight(epoch)
        for xb, yb, kb, mb in loader:
            xb, yb, kb, mb = (t.to(device) for t in (xb, yb, kb, mb))
            soh, rate = model(xb)
            m = mb > 0
            l_data = F.huber_loss(soh[m], yb[m], delta=float(tr_cfg["data_huber_delta"]))
            l_mono, l_smooth, l_ode, l_range = physics_losses(soh, rate, kb, mb, eps, sigma)
            acc["l_data"] += float(l_data)
            acc["l_mono"] += float(l_mono)
            acc["l_smooth"] += float(l_smooth)
            acc["l_ode"] += float(l_ode)
            acc["l_range"] += float(l_range)
            loss = l_data + w * (
                lam_eff["mono"] * l_mono
                + lam_eff["smooth"] * l_smooth
                + lam_eff["ode"] * l_ode
                + lam_eff["range"] * l_range
            )
            if not torch.isfinite(loss):
                n_nonfinite += 1
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += float(loss)
            n_batch += 1
        if n_nonfinite:
            print(f"warning: skipped {n_nonfinite} non-finite batches at epoch {epoch}", flush=True)

        val_pred = predict_rows(model, val_x, device)
        val_mae = float(mean_absolute_error(val_sub["SOH_pct"], val_pred * 100.0))
        sched.step(val_mae)
        # 每轮按当前残差滚动自适应：物理项总贡献 ≈ ratio × 数据项
        data_ref = acc["l_data"] / max(1, n_batch)
        lam_scales = {k: acc[f"l_{k}"] / max(1, n_batch) + 1e-12 for k in lam_eff}
        for k, lam_key in (("mono", "lambda_mono"), ("smooth", "lambda_smooth"),
                           ("ode", "lambda_ode"), ("range", "lambda_range")):
            if float(physics[lam_key]) > 0:
                lam_eff[k] = ratio * data_ref / lam_scales[k] / 4.0

        history.append({"epoch": epoch, "train_loss": run_loss / max(1, n_batch),
                        "val_MAE_pp": val_mae, "phys_weight": w,
                        "lr": float(opt.param_groups[0]["lr"]),
                        "lam_mono_eff": lam_eff["mono"], "lam_smooth_eff": lam_eff["smooth"],
                        "lam_ode_eff": lam_eff["ode"], "lam_range_eff": lam_eff["range"],
                        **{k: v / max(1, n_batch) for k, v in acc.items()}})

        if val_mae < best:
            best = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        print(f"[{args.ablation} seed={seed}] epoch {epoch:03d} "
              f"loss={run_loss / max(1, n_batch):.4f} val_MAE={val_mae:.4f} pp "
              f"best={best:.4f}@{best_epoch}", flush=True)

        if epoch - best_epoch >= patience:
            print(f"early stopping at epoch {epoch} (patience {patience})", flush=True)
            break

    model.load_state_dict(best_state)
    train_time = time.time() - t0

    rows = [{"ablation": args.ablation, "seed": seed, "split": "val",
             "best_epoch": best_epoch, "best_val_MAE_pp": best,
             "train_time_s": round(train_time, 1), "n_params": n_params,
             "sigma_fade": sigma}]
    val_pred = predict_rows(model, val_x, device)
    val_pred = np.nan_to_num(val_pred, nan=0.775, posinf=1.05, neginf=0.5)
    rows[0].update(metrics_block(val_sub, val_pred))

    test_pred = predict_rows(model, test_x, device)
    test_pred = np.nan_to_num(test_pred, nan=0.775, posinf=1.05, neginf=0.5)
    test_metrics = metrics_block(test_sub, test_pred)
    rows.append({"ablation": args.ablation, "seed": seed, "split": "test",
                 "best_epoch": best_epoch, "best_val_MAE_pp": best,
                 "train_time_s": round(train_time, 1), "n_params": n_params,
                 "sigma_fade": sigma, **test_metrics})

    tag = f"{args.ablation}_seed{seed}"
    pd.DataFrame(history).to_csv(out_dir / f"history_{tag}.csv", index=False)

    pred_df = test_sub[["cell_id", "cycle_number", "SOH_pct"]].copy()
    pred_df["pred_pp"] = test_pred * 100.0
    pred_df.to_csv(out_dir / f"pred_test_{tag}.csv", index=False)

    metrics_path = out_dir / "metrics_all.csv"
    mdf = pd.DataFrame(rows)
    if metrics_path.exists():
        old = pd.read_csv(metrics_path)
        mdf = pd.concat([old, mdf], ignore_index=True)
    mdf.to_csv(metrics_path, index=False)

    run_cfg = {
        "ablation": args.ablation, "seed": seed,
        "config": cfg, "physics_effective": physics,
        "lam_eff": lam_eff, "lam_scales": lam_scales,
        "n_params": n_params, "best_epoch": best_epoch, "best_val_MAE_pp": best,
        "sigma_fade": sigma, "train_time_s": round(train_time, 1),
        "device": str(device),
        "features": [str(data_path)],
        "seeds": seed,
    }
    (out_dir / f"run_{tag}.json").write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"state_dict": best_state, "config": cfg, "ablation": args.ablation,
                "seed": seed, "best_epoch": best_epoch, "best_val_MAE_pp": best,
                "sigma_fade": sigma},
               out_dir / f"ckpt_{tag}.pt")

    print(f"\n[{tag}] best val MAE {best:.4f} pp (epoch {best_epoch})")
    print(f"[{tag}] test: " + ", ".join(
        f"{k}={test_metrics[k]:.4f}" for k in ("MAE_pp", "RMSE_pp", "R2", "MAE_macro_pp", "worst_cell_MAE_pp")))
    print(f"[{tag}] outputs -> {out_dir}")


if __name__ == "__main__":
    main()
