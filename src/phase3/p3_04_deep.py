"""Phase 3 - Step 4: neural-network models, OOF predictions for every scenario x data tier.

Sequence models (input = 12-month window of the tier's dynamic ISIMIP variables ending at the target month;
static attributes are appended to every time step, except EA-LSTM which uses them only in the input gate):
  LSTM         single-layer LSTM (Hochreiter & Schmidhuber 1997), 64 units
  EA-LSTM      entity-aware LSTM (Kratzert et al. 2019): input gate driven by static attributes only
  TCN          causal dilated 1-D convolutions (dilations 1, 2, 4; Bai et al. 2018)
  Transformer  2-layer encoder, 4 heads, learned positional embedding (Vaswani et al. 2017)
Tabular models (same design matrix as the boosted trees, incl. antecedent features):
  MLP          2 x 128 ReLU, dropout 0.1
  KAN          Kolmogorov-Arnold network [n_in, 16, 1], cubic B-splines on 8 grid intervals + SiLU base
               (Liu et al. 2024; 'efficient-KAN' formulation)
Training: standardised inputs/target (training statistics only), AdamW (lr 1e-3, wd 1e-4), batch 256, MSE,
early stopping (patience `nn_patience`) on a hold-out of 15 % of the training grid cells; mean of the
ensemble over `nn_seeds`. Fixed architectures (no tuning) - stated as such in the manuscript.

Usage: python src/phase3/p3_04_deep.py [--models LSTM ...] [--tiers T1 ...] [--scenarios ...] [--device auto|cpu|cuda]
                                       [--jobs N] [--quick] [--force]
Output: data/processed/phase3/oof_<model>.parquet, outputs/phase3/tables/nn_training_<model>.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import get_logger, load_config, resolve  # noqa: E402
from src.utils.ml import (cat_cols, design_matrix, dyn_cols, inner_holdout, merge_parts, outer_splits,  # noqa: E402
                          part_files, run_settings, stat_cols)

SEQ_MODELS = ["LSTM", "EA-LSTM", "TCN", "Transformer"]
TAB_MODELS = ["MLP", "KAN"]


# ================================================================== architectures
class LSTMNet(nn.Module):
    def __init__(self, nd, ns, h=64):
        super().__init__()
        self.rnn = nn.LSTM(nd + ns, h, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(self, xd, xs):
        x = torch.cat([xd, xs.unsqueeze(1).expand(-1, xd.shape[1], -1)], -1)
        o, _ = self.rnn(x)
        return self.head(o[:, -1]).squeeze(-1)


class EALSTMNet(nn.Module):
    """Kratzert et al. (2019): i = sigma(W_s x_s + b_s) is constant in time; f, g, o depend on dynamic inputs."""

    def __init__(self, nd, ns, h=64):
        super().__init__()
        self.h = h
        self.inp = nn.Linear(max(ns, 1), h)
        self.dyn = nn.Linear(nd + h, 3 * h)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(self, xd, xs):
        if xs.shape[1] == 0:
            xs = xd.new_zeros(xd.shape[0], 1)
        i = torch.sigmoid(self.inp(xs))
        hh = xd.new_zeros(xd.shape[0], self.h)
        c = xd.new_zeros(xd.shape[0], self.h)
        for t in range(xd.shape[1]):
            f, g, o = self.dyn(torch.cat([xd[:, t], hh], -1)).chunk(3, -1)
            c = torch.sigmoid(f) * c + i * torch.tanh(g)
            hh = torch.sigmoid(o) * torch.tanh(c)
        return self.head(hh).squeeze(-1)


class TCNNet(nn.Module):
    def __init__(self, nd, ns, ch=32, k=3):
        super().__init__()
        layers, cin = [], nd + ns
        for d in (1, 2, 4):
            layers += [nn.ConstantPad1d(((k - 1) * d, 0), 0.0), nn.Conv1d(cin, ch, k, dilation=d), nn.ReLU(),
                       nn.Dropout(0.1)]
            cin = ch
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(ch, 1)

    def forward(self, xd, xs):
        x = torch.cat([xd, xs.unsqueeze(1).expand(-1, xd.shape[1], -1)], -1).transpose(1, 2)
        return self.head(self.net(x)[:, :, -1]).squeeze(-1)


class TransformerNet(nn.Module):
    def __init__(self, nd, ns, d=32, L=12):
        super().__init__()
        self.emb = nn.Linear(nd + ns, d)
        self.pos = nn.Parameter(torch.zeros(1, L, d))
        layer = nn.TransformerEncoderLayer(d, 4, 64, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(d, 1)

    def forward(self, xd, xs):
        x = torch.cat([xd, xs.unsqueeze(1).expand(-1, xd.shape[1], -1)], -1)
        z = self.enc(self.emb(x) + self.pos[:, : x.shape[1]])
        return self.head(z[:, -1]).squeeze(-1)


class MLPNet(nn.Module):
    def __init__(self, n, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, h), nn.ReLU(),
                                 nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(self, x, _=None):
        return self.net(x).squeeze(-1)


class KANLayer(nn.Module):
    """phi(x) = w_b * SiLU(x) + sum_k c_k B_k(x), B-splines of order 3 on a uniform grid over [-3, 3]."""

    def __init__(self, nin, nout, grid=8, order=3, lo=-3.0, hi=3.0):
        super().__init__()
        hstep = (hi - lo) / grid
        g = torch.arange(-order, grid + order + 1, dtype=torch.float32) * hstep + lo
        self.register_buffer("grid", g.expand(nin, -1).contiguous())
        self.order = order
        self.base = nn.Linear(nin, nout)
        self.coef = nn.Parameter(torch.randn(nout, nin, grid + order) * 0.1 / np.sqrt(nin))

    def bsplines(self, x):
        g = self.grid
        x = x.unsqueeze(-1)
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.order + 1):
            b = ((x - g[:, : -(k + 1)]) / (g[:, k:-1] - g[:, : -(k + 1)]) * b[..., :-1]
                 + (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * b[..., 1:])
        return b  # (batch, nin, grid + order)

    def forward(self, x):
        x = x.clamp(-2.999, 2.999)
        return self.base(nn.functional.silu(x)) + torch.einsum("bik,oik->bo", self.bsplines(x), self.coef)


class KANNet(nn.Module):
    def __init__(self, n, h=16):
        super().__init__()
        self.l1, self.l2 = KANLayer(n, h), KANLayer(h, 1)

    def forward(self, x, _=None):
        return self.l2(torch.tanh(self.l1(x)) * 2.5).squeeze(-1)


def build(name, nd, ns):
    return {"LSTM": lambda: LSTMNet(nd, ns), "EA-LSTM": lambda: EALSTMNet(nd, ns), "TCN": lambda: TCNNet(nd, ns),
            "Transformer": lambda: TransformerNet(nd, ns), "MLP": lambda: MLPNet(nd), "KAN": lambda: KANNet(nd)}[name]()


# ================================================================== data preparation (training statistics only)
def static_matrix(ft, tier, cats):
    S = ft[stat_cols(tier)].astype("float32").copy()
    for c in cat_cols(tier):
        v = pd.Categorical(ft[c].astype(str), categories=cats[c])
        for k in cats[c]:
            S[f"{c}={k}"] = (v == k).astype("float32")
    return S


def standardise(tr: np.ndarray, *others, axis=0):
    """Median-impute + z-score with training statistics; adds no information from test rows."""
    med = np.nanmedian(tr, axis=axis, keepdims=True)
    med = np.where(np.isfinite(med), med, 0.0)
    f = lambda a: np.where(np.isfinite(a), a, med)  # noqa: E731
    trf = f(tr)
    mu, sd = trf.mean(axis=axis, keepdims=True), trf.std(axis=axis, keepdims=True)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return [((f(a) - mu) / sd).astype("float32") for a in (tr, *others)]


def prepare(name, ft, seq, seq_cols, tier, tr, te, cats):
    """Returns tensors (xd_tr, xs_tr, xd_te, xs_te); xs is empty for tabular models."""
    if name in TAB_MODELS:
        X = design_matrix(ft, tier, one_hot=True, categories=cats).to_numpy("float32")
        miss = np.isnan(X[tr]).any(axis=0)  # missing-value indicators for incompletely observed columns
        X = np.concatenate([X, np.isnan(X[:, miss]).astype("float32")], axis=1)
        a, b = standardise(X[tr], X[te])
        z = np.zeros((len(a), 0), "float32"), np.zeros((len(b), 0), "float32")
        return a, z[0], b, z[1]
    idx = [list(seq_cols).index(c) for c in dyn_cols(tier)]
    D = seq[:, :, idx]
    S = static_matrix(ft, tier, cats).to_numpy("float32")
    miss = np.isnan(S[tr]).any(axis=0)
    S = np.concatenate([S, np.isnan(S[:, miss]).astype("float32")], axis=1)
    dtr, dte = standardise(D[tr].reshape(-1, D.shape[2]), D[te].reshape(-1, D.shape[2]))
    str_, ste = standardise(S[tr], S[te])
    return dtr.reshape(len(tr), D.shape[1], -1), str_, dte.reshape(len(te), D.shape[1], -1), ste


# ================================================================== training
def train_one(name, xd, xs, y, va_mask, seed, max_epochs, patience, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    nd = xd.shape[-1]
    net = build(name, nd, xs.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xd, Xs, Y = (torch.from_numpy(a).to(device) for a in (xd, xs, y.astype("float32")))
    tri, vai = np.where(~va_mask)[0], np.where(va_mask)[0]
    vai_t = torch.from_numpy(vai).to(device)
    best, best_state, wait, ep = np.inf, None, 0, 0
    for ep in range(max_epochs):
        net.train()
        perm = np.random.permutation(tri)
        for k in range(0, len(perm), 256):
            b = torch.from_numpy(perm[k:k + 256]).to(device)
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(Xd[b], Xs[b]), Y[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xd[vai_t], Xs[vai_t]), Y[vai_t]).item()
        if v < best - 1e-5:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best, ep + 1


def run_job(name, ft, seq, seq_cols, tier, sc, sid, tr, te, cats, seeds, max_epochs, patience, device="cpu",
            threads=1):
    torch.set_num_threads(threads)
    t0 = time.time()
    xd_tr, xs_tr, xd_te, xs_te = prepare(name, ft, seq, seq_cols, tier, tr, te, cats)
    y = ft["ET"].to_numpy(float)
    ym, ys = y[tr].mean(), y[tr].std()
    preds, info = [], []
    for s in seeds:
        _, va = inner_holdout(ft.iloc[tr].reset_index(drop=True), 0.15, s)
        mask = np.zeros(len(tr), bool)
        mask[va] = True
        net, vloss, ep = train_one(name, xd_tr, xs_tr, (y[tr] - ym) / ys, mask, s, max_epochs, patience, device)
        with torch.no_grad():
            preds.append(net(torch.from_numpy(xd_te).to(device), torch.from_numpy(xs_te).to(device)).cpu().numpy()
                         * ys + ym)
        info.append((vloss, ep))
    p = np.mean(preds, axis=0)
    out = ft.iloc[te][["Site_ID", "year", "month"]].assign(scenario=sc, tier=tier, split=sid, model=name,
                                                           ET_pred=p.astype("float32"),
                                                           ET_sd_seeds=np.std(preds, axis=0).astype("float32"))
    rec = {"model": name, "scenario": sc, "tier": tier, "split": sid, "n_train": len(tr), "n_test": len(te),
           "val_mse_std": float(np.mean([i[0] for i in info])), "epochs": float(np.mean([i[1] for i in info])),
           "rmse_test": float(np.sqrt(np.mean((p - y[te]) ** 2))), "seconds": round(time.time() - t0, 1)}
    return out, rec


def resolve_device(device: str | None) -> str:
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def main(models=None, tiers=None, jobs=None, scenarios=None, quick=False, force=False, device="auto") -> None:
    """Each (model, scenario, tier) is checkpointed in data/processed/phase3/parts/ as soon as it is finished;
    a rerun skips finished units (resume) unless force=True. CPU: outer splits run in `jobs` parallel processes
    (1 thread each). GPU: splits run one after another on the GPU."""
    cfg = load_config()
    p3 = cfg["phase3"]
    st = run_settings(p3, quick)
    log = get_logger("p3_04_deep", cfg)
    d3, tabs = resolve(p3["data_dir"]), resolve(p3["out_dir"]) / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    jobs = 1 if device != "cpu" else (jobs or max(1, (os.cpu_count() or 2) - 1))
    ft = pd.read_parquet(d3 / "features.parquet")
    z = np.load(d3 / "sequences.npz", allow_pickle=True)
    seq, seq_cols = z["X"], list(z["cols"])
    cats = {c: sorted(ft[c].astype(str).unique()) for c in ["cluster", "IGBP", "water_input"]}
    models = models or TAB_MODELS + SEQ_MODELS
    log.info("Neural models %s | device %s | parallel jobs %d | seeds %s | quick=%s", models, device, jobs,
             st["nn_seeds"], quick)
    for name in models:
        t0 = time.time()
        for sc in scenarios or st["scenarios"]:
            for tier in tiers or st["tiers"]:
                f_oof, f_info = part_files(d3, name, sc, tier, quick)
                if f_oof.exists() and not force:
                    log.info("skip %s %s %s (checkpoint exists)", name, sc, tier)
                    continue
                t1 = time.time()
                splits = list(outer_splits(ft, sc))
                if st["max_splits"] is not None:
                    splits = splits[: st["max_splits"]]
                args = [(name, ft, seq, seq_cols, tier, sc, sid, tr, te, cats, st["nn_seeds"], st["nn_max_epochs"],
                         st["nn_patience"], device, 1 if jobs > 1 else (os.cpu_count() or 1))
                        for sid, tr, te in splits]
                if jobs > 1:
                    res = Parallel(n_jobs=jobs, verbose=0)(delayed(run_job)(*a) for a in args)
                else:
                    res = [run_job(*a) for a in args]
                pd.concat([r[0] for r in res], ignore_index=True).to_parquet(f_oof, index=False)
                rec = pd.DataFrame([r[1] for r in res])
                rec.to_csv(f_info, index=False)
                log.info("%s %s %s: mean test RMSE %.2f, %.1f min", name, sc, tier, rec["rmse_test"].mean(),
                         (time.time() - t1) / 60)
        n = merge_parts(d3, tabs, name, "nn_training", quick)
        log.info("== %s finished in %.1f min (%d units merged)", name, (time.time() - t0) / 60, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--tiers", nargs="*")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--jobs", type=int, help="parallel processes on CPU (default: cores - 1)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(a.models, a.tiers, a.jobs, a.scenarios, a.quick, a.force, a.device)
