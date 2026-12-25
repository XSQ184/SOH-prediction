# -*- coding: utf-8 -*-
"""路线 B：自主深度模型（原始充电序列 + 10 维 HI）。

两条结果线（同一脚本）：
  N2  无物理 CNN 基线        （与 B1 同结构、同输入，仅损失不同）
  B1  PINN 完整物理模型    （拉伸指数弛豫重建 + 软单调/平滑/ODE/范围）
消融：
  B2  去重建（lambda_rec=0，保留轨迹物理）
  B3  自由解码器（MLP 重建 64 点，不用拉伸指数）
  B5  去轨迹物理（只保留重建）

参考：
  - 逐循环 1D-CNN + 8 区间 mask-aware pooling + 共享权重：课程 PPT 第 75 页
  - 双分支（序列 + 标量 HI）融合：Parallel TCN-Transformer, Frontiers in Energy 2026；
    Dual-branch global/local, MDPI Batteries 2026
  - 复合损失 L_data + αL_PDE + βL_mono、物理项归一化、分阶段训练：PINN4SOH,
    Nature Communications 15:4332, 2024
  - CV 电流拉伸指数弛豫：PLAN §12.3（y(u) = (1-r∞)exp(-(u/τ)^β) + r∞）
  - CNN + mask pooling / 多尺度时间注意力：ResCNN, MDPI Batteries 12(7):232

用法（项目根目录）：
  python src/models/route_b.py --config configs/route_b.yaml --seed 42 --ablation B1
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
from torch.utils.data import DataLoader, Dataset

ABLATIONS = {
    "N2": {"lambda_rec": 0.0, "lambda_mono": 0.0, "lambda_smooth": 0.0,
           "lambda_ode": 0.0, "lambda_range": 0.0, "decoder": "physics"},
    "B1": {},
    "B2": {"lambda_rec": 0.0},
    "B3": {"decoder": "free"},
    "B5": {"lambda_mono": 0.0, "lambda_smooth": 0.0, "lambda_ode": 0.0},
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
def load_all(cfg: dict, max_cells: int = 0):
    df = pd.read_csv(cfg["data"]["features"], low_memory=False)
    for c in cfg["data"]["filter"]:
        df = df[df[c].fillna(False).astype(bool)]
    df = df[df["split"].isin(["train", "val", "test"])].copy()
    if max_cells:
        keep = set()
        for sp in ("train", "val", "test"):
            cells = df[df["split"] == sp]["cell_id"].unique()[:max_cells]
            keep.update(map(str, cells))
        df = df[df["cell_id"].isin(keep)].copy()
    df = df.sort_values(["cell_id", "cycle_number"]).reset_index(drop=True)

    seq_dir = Path(cfg["data"]["seq_dir"])
    seq_parts, mask_parts = [], []
    for cell, g in df.groupby("cell_id", sort=False):
        npz = np.load(seq_dir / f"{cell}.npz")
        ci = g["cycle_index"].to_numpy()
        seq_parts.append(npz["seq"][ci].astype(np.float32))
        mask_parts.append(npz["mask"][ci].astype(np.float32))
    seq = np.concatenate(seq_parts) if seq_parts else np.zeros((0, 64), np.float32)
    smask = np.concatenate(mask_parts) if mask_parts else np.zeros((0, 64), np.float32)
    seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)
    smask = np.nan_to_num(smask, nan=0.0, posinf=0.0, neginf=0.0)
    if len(seq) != len(df):
        raise RuntimeError(f"sequence rows {len(seq)} != feature rows {len(df)}")
    return df, seq, smask


def fit_hi(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    feats = cfg["features"]["names"]
    logs = set(cfg["features"]["log1p"])
    med = df[df["split"] == "train"][feats].median().fillna(0.0)

    def transform(sub):
        X = sub[feats].replace([np.inf, -np.inf], np.nan).fillna(med).copy()
        for c in logs:
            X[c] = np.log1p(X[c].clip(lower=0))
        X = X.replace([np.inf, -np.inf], np.nan).fillna(med)
        return X

    scaler = StandardScaler().fit(transform(df[df["split"] == "train"]))
    X = transform(df)
    Xs = scaler.transform(X).astype(np.float32)
    return np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)


def compute_sigma_fade(train_df: pd.DataFrame) -> float:
    vals = []
    for _, g in train_df.groupby("cell_id"):
        g = g.sort_values("cycle_number")
        k = g["cycle_number"].to_numpy(dtype=float)
        s = g["SOH"].to_numpy(dtype=float)
        m = np.diff(k) == 1
        if m.any():
            vals.append(np.abs(np.diff(s)[m]))
    return float(np.median(np.concatenate(vals))) if vals else 1e-4


def make_chunks(df, X_hi, seq, smask, chunk_len, stride):
    chunks = []
    hi_all = X_hi
    soh_all = df["SOH"].to_numpy(np.float32)
    cyc_all = df["cycle_number"].to_numpy(np.float32)
    groups = df.groupby("cell_id", sort=False).indices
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
            m = len(p)
            pad = chunk_len - m
            hi = hi_all[p].astype(np.float32)
            sq = seq[p].astype(np.float32)
            sm = smask[p].astype(np.float32)
            y = soh_all[p].astype(np.float32)
            k = cyc_all[p].astype(np.float32)
            lm = np.ones(m, dtype=np.float32)
            if pad:
                hi = np.pad(hi, ((0, pad), (0, 0)))
                sq = np.pad(sq, ((0, pad), (0, 0)))
                sm = np.pad(sm, ((0, pad), (0, 0)))
                y = np.pad(y, (0, pad))
                k = np.pad(k, (0, pad), constant_values=-1e6)
                lm = np.pad(lm, (0, pad))
            chunks.append((hi, sq, sm, y, k, lm))
    return chunks


class ChunkDS(Dataset):
    def __init__(self, chunks):
        self.chunks = chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        hi, sq, sm, y, k, lm = self.chunks[i]
        return (torch.from_numpy(hi), torch.from_numpy(sq), torch.from_numpy(sm),
                torch.from_numpy(y), torch.from_numpy(k), torch.from_numpy(lm))


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class SeqEncoder(nn.Module):
    """逐循环 1D-CNN + 8 区间 mask-aware pooling（PPT 75 页）。"""

    def __init__(self, channels, kernels, out_dim, dropout=0.1, n_seg=8):
        super().__init__()
        self.n_seg = n_seg
        layers = []
        in_c = 1
        for c, k in zip(channels, kernels):
            layers += [nn.Conv1d(in_c, c, k, padding=k // 2), nn.GELU(), nn.Dropout(dropout)]
            in_c = c
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(in_c * n_seg, out_dim)

    def forward(self, x, mask):
        # x [B,1,L], mask [B,L]
        h = self.conv(x)                                    # [B,C,L]
        B, C, L = h.shape
        seg = L // self.n_seg
        hs = h[:, :, :seg * self.n_seg].reshape(B, C, self.n_seg, seg)
        ms = mask[:, None, :seg * self.n_seg].reshape(B, 1, self.n_seg, seg)
        pooled = (hs * ms).sum(3) / (ms.sum(3) + 1e-6)      # [B,C,n_seg]
        return self.proj(pooled.flatten(1))                 # [B,out_dim]


class RouteB(nn.Module):
    def __init__(self, in_hi, seq_len, cn, ks, hid, dropout, sigma_fade,
                 decoder="physics", n_seg=8):
        super().__init__()
        self.seq_enc = SeqEncoder(cn, ks, hid[2], dropout, n_seg)
        self.hi_mlp = nn.Sequential(
            nn.Linear(in_hi, hid[0]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid[0], hid[1]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid[1], hid[2]), nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hid[2] * 2, hid[3]), nn.LayerNorm(hid[3]), nn.GELU(),
        )
        self.soh_head = nn.Linear(hid[3], 1)
        self.rate_head = nn.Linear(hid[3], 1)
        self.phys_head = nn.Linear(hid[3], 3)               # log_tau, beta_pre, rinf_pre
        self.decoder = decoder
        self.seq_len = seq_len
        if decoder == "free":
            self.free = nn.Sequential(
                nn.Linear(hid[3], 128), nn.GELU(), nn.Linear(128, seq_len),
            )
        self.register_buffer("sigma_fade", torch.tensor(sigma_fade))

    def forward(self, hi, seq, smask):
        # hi [B,T,10], seq [B,T,L], smask [B,T,L]
        B, T, L = seq.shape
        h = self.seq_enc(seq.reshape(B * T, 1, L), smask.reshape(B * T, L)).reshape(B, T, -1)
        g = self.hi_mlp(hi)
        f = self.fuse(torch.cat([h, g], dim=-1))            # [B,T,H]
        soh = 0.5 + 0.55 * torch.sigmoid(self.soh_head(f).squeeze(-1))
        rate = F.softplus(self.rate_head(f).squeeze(-1)) * self.sigma_fade

        if self.decoder == "free":
            yhat = 1.2 * torch.sigmoid(self.free(f))        # [B,T,L]
        else:
            p = self.phys_head(f)                           # [B,T,3]
            tau = 0.05 + F.softplus(p[..., 0])
            beta = 0.3 + 1.7 * torch.sigmoid(p[..., 1])
            rinf = 0.2 * torch.sigmoid(p[..., 2])
            u = torch.linspace(0.0, 1.0, L, device=seq.device).clamp_min(1e-2)
            base = torch.exp(-((u.view(1, 1, L) / tau.unsqueeze(-1).clamp(min=1e-2))
                               ** beta.unsqueeze(-1)))
            yhat = (1 - rinf.unsqueeze(-1)) * base + rinf.unsqueeze(-1)
        return soh, rate, yhat


def physics_losses(soh, rate, cycle, mask, eps, sigma):
    """数值稳定版（与 pinn_a.py 一致）：mono/smooth/ode 均归一化到 O(1)。"""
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
# eval
# --------------------------------------------------------------------------- #
def predict_rows(model, hi, seq, smask, device):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(hi), 8192):
            h = torch.from_numpy(hi[i:i + 8192]).unsqueeze(1).to(device)
            s = torch.from_numpy(seq[i:i + 8192]).unsqueeze(1).to(device)
            m = torch.from_numpy(smask[i:i + 8192]).unsqueeze(1).to(device)
            soh, _, _ = model(h, s, m)
            out.append(soh.squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.array([], np.float32)


def metrics_block(sub: pd.DataFrame, pred: np.ndarray) -> dict:
    y = sub["SOH_pct"].to_numpy(dtype=float)
    p = pred * 100.0
    tmp = sub[["cell_id"]].copy()
    tmp["err"] = np.abs(p - y)
    per_cell = np.asarray([g["err"].mean() for _, g in tmp.groupby("cell_id")])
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
    ap.add_argument("--config", default="configs/route_b.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ablation", default="B1", choices=sorted(ABLATIONS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    set_seed(seed)

    out_dir = Path(args.out or cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df, seq, smask = load_all(cfg, args.max_cells)
    X_hi = fit_hi(df, cfg)
    sigma = compute_sigma_fade(df[df["split"] == "train"])

    physics = dict(cfg["physics"])
    physics.update(ABLATIONS[args.ablation])
    decoder = physics.get("decoder", "physics")
    ratio = float(physics.get("ratio", 0.1))   # 物理项（含重建）总贡献目标：数据项的 10%

    idx = {sp: df.index[df["split"] == sp].to_numpy() for sp in ("train", "val", "test")}
    sub = {sp: df.loc[idx[sp]].reset_index(drop=True) for sp in idx}
    hi_sp = {sp: X_hi[idx[sp]] for sp in idx}
    seq_sp = {sp: seq[idx[sp]] for sp in idx}
    sm_sp = {sp: smask[idx[sp]] for sp in idx}

    tr_cfg = cfg["training"]
    epochs = int(args.epochs or tr_cfg["epochs"])
    chunks = make_chunks(sub["train"], hi_sp["train"], seq_sp["train"], sm_sp["train"],
                         int(tr_cfg["chunk_len"]), int(tr_cfg["stride"]))
    loader = DataLoader(ChunkDS(chunks), batch_size=int(tr_cfg["batch_size"]),
                        shuffle=True, drop_last=False)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = RouteB(
        in_hi=len(cfg["features"]["names"]), seq_len=int(cfg["model"]["seq_len"]),
        cn=cfg["model"]["channels"], ks=cfg["model"]["kernels"],
        hid=cfg["model"]["hidden"], dropout=float(cfg["model"]["dropout"]),
        sigma_fade=sigma, decoder=decoder, n_seg=int(cfg["model"]["n_seg"]),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["lr"]),
                            weight_decay=float(tr_cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)
    warmup = int(physics["warmup_epochs"])
    ramp = int(physics["ramp_epochs"])
    patience = int(tr_cfg["patience"])

    def phys_weight(epoch):
        if epoch <= warmup:
            return 0.0
        return min(1.0, (epoch - warmup) / max(1, ramp))

    best = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history = []
    lam_eff = {"rec": 0.0, "mono": 0.0, "smooth": 0.0, "ode": 0.0, "range": 0.0}
    lam_scales = {}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, n_batch = 0.0, 0
        n_nonfinite = 0
        acc = {"l_data": 0.0, "l_rec": 0.0, "l_mono": 0.0, "l_smooth": 0.0,
               "l_ode": 0.0, "l_range": 0.0}
        w = phys_weight(epoch)
        for hi, sq, sm, y, k, lm in loader:
            hi, sq, sm, y, k, lm = (t.to(device) for t in (hi, sq, sm, y, k, lm))
            soh, rate, yhat = model(hi, sq, sm)
            m = lm > 0
            l_data = F.huber_loss(soh[m], y[m], delta=float(tr_cfg["data_huber_delta"]))
            valid = sm > 0
            # 仅在重建项启用时构建其计算图，避免 0 * l_rec 的 0×inf 梯度
            if lam_eff["rec"] > 0:
                l_rec = (F.huber_loss(yhat[valid], sq[valid], delta=float(tr_cfg["rec_huber_delta"]))
                         if valid.any() else soh.new_tensor(0.0))
            else:
                l_rec = soh.new_tensor(0.0)
            l_mono, l_smooth, l_ode, l_range = physics_losses(soh, rate, k, lm,
                                                              float(physics["eps_mono"]), sigma)
            acc["l_data"] += float(l_data)
            acc["l_rec"] += float(l_rec)
            acc["l_mono"] += float(l_mono)
            acc["l_smooth"] += float(l_smooth)
            acc["l_ode"] += float(l_ode)
            acc["l_range"] += float(l_range)
            loss = l_data + w * (
                lam_eff["rec"] * l_rec
                + lam_eff["mono"] * l_mono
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

        val_pred = predict_rows(model, hi_sp["val"], seq_sp["val"], sm_sp["val"], device)
        if not np.isfinite(val_pred).all():
            print(f"warning: non-finite val predictions at epoch {epoch}; sanitizing", flush=True)
            val_pred = np.nan_to_num(val_pred, nan=0.775, posinf=1.05, neginf=0.5)
        val_mae = float(mean_absolute_error(sub["val"]["SOH_pct"], val_pred * 100.0))
        sched.step(val_mae)

        # 每轮按当前残差滚动自适应：物理项（含重建）总贡献 ≈ ratio × 数据项
        data_ref = acc["l_data"] / max(1, n_batch)
        lam_scales = {k: acc[f"l_{k}"] / max(1, n_batch) + 1e-12 for k in lam_eff}
        for k, lam_key in (("rec", "lambda_rec"), ("mono", "lambda_mono"),
                           ("smooth", "lambda_smooth"), ("ode", "lambda_ode"),
                           ("range", "lambda_range")):
            if float(physics[lam_key]) > 0:
                lam_eff[k] = ratio * data_ref / lam_scales[k] / 5.0

        history.append({"epoch": epoch, "train_loss": run_loss / max(1, n_batch),
                        "val_MAE_pp": val_mae, "phys_weight": w,
                        "lr": float(opt.param_groups[0]["lr"]),
                        "lam_rec_eff": lam_eff["rec"], "lam_mono_eff": lam_eff["mono"],
                        "lam_smooth_eff": lam_eff["smooth"], "lam_ode_eff": lam_eff["ode"],
                        **{k: v / max(1, n_batch) for k, v in acc.items()}})

        if val_mae < best:
            best, best_epoch = val_mae, epoch
            best_state = copy.deepcopy(model.state_dict())

        print(f"[{args.ablation} seed={seed}] epoch {epoch:03d} "
              f"loss={run_loss / max(1, n_batch):.4f} val_MAE={val_mae:.4f} pp "
              f"best={best:.4f}@{best_epoch}", flush=True)
        if epoch - best_epoch >= patience:
            print(f"early stopping at epoch {epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    train_time = time.time() - t0

    val_pred = predict_rows(model, hi_sp["val"], seq_sp["val"], sm_sp["val"], device)
    test_pred = predict_rows(model, hi_sp["test"], seq_sp["test"], sm_sp["test"], device)
    val_pred = np.nan_to_num(val_pred, nan=0.775, posinf=1.05, neginf=0.5)
    test_pred = np.nan_to_num(test_pred, nan=0.775, posinf=1.05, neginf=0.5)

    rows = [
        {"ablation": args.ablation, "seed": seed, "split": "val",
         "best_epoch": best_epoch, "best_val_MAE_pp": best,
         "train_time_s": round(train_time, 1), "n_params": n_params,
         "sigma_fade": sigma, "decoder": decoder, **metrics_block(sub["val"], val_pred)},
        {"ablation": args.ablation, "seed": seed, "split": "test",
         "best_epoch": best_epoch, "best_val_MAE_pp": best,
         "train_time_s": round(train_time, 1), "n_params": n_params,
         "sigma_fade": sigma, "decoder": decoder, **metrics_block(sub["test"], test_pred)},
    ]

    tag = f"{args.ablation}_seed{seed}"
    pd.DataFrame(history).to_csv(out_dir / f"history_{tag}.csv", index=False)
    pred_df = sub["test"][["cell_id", "cycle_number", "SOH_pct"]].copy()
    pred_df["pred_pp"] = test_pred * 100.0
    pred_df.to_csv(out_dir / f"pred_test_{tag}.csv", index=False)

    metrics_path = out_dir / "metrics_all.csv"
    mdf = pd.DataFrame(rows)
    if metrics_path.exists():
        old = pd.read_csv(metrics_path)
        old = old[~((old.ablation == args.ablation) & (old.seed == seed))]
        mdf = pd.concat([old, mdf], ignore_index=True)
    mdf.to_csv(metrics_path, index=False)

    run_cfg = {"ablation": args.ablation, "seed": seed, "config": cfg,
               "physics_effective": physics, "decoder": decoder,
               "lam_eff": lam_eff, "lam_scales": lam_scales,
               "n_params": n_params, "best_epoch": best_epoch,
               "best_val_MAE_pp": best, "sigma_fade": sigma,
               "train_time_s": round(train_time, 1), "device": str(device)}
    (out_dir / f"run_{tag}.json").write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    torch.save({"state_dict": best_state, "config": cfg, "ablation": args.ablation,
                "seed": seed, "best_epoch": best_epoch, "best_val_MAE_pp": best,
                "sigma_fade": sigma}, out_dir / f"ckpt_{tag}.pt")

    tm = rows[1]
    print(f"\n[{tag}] best val MAE {best:.4f} pp (epoch {best_epoch})")
    print(f"[{tag}] test: MAE_pp={tm['MAE_pp']:.4f}, RMSE_pp={tm['RMSE_pp']:.4f}, "
          f"R2={tm['R2']:.4f}, MAE_macro={tm['MAE_macro_pp']:.4f}, "
          f"worst_cell={tm['worst_cell_MAE_pp']:.4f}")
    print(f"[{tag}] outputs -> {out_dir}")


if __name__ == "__main__":
    main()
