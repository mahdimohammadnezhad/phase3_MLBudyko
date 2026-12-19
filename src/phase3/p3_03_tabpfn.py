"""Phase 3 - Step 3: TabPFN v2 (Hollmann et al. 2025, Nature) - in-context learning foundation model for tables.

TabPFN needs no training or tuning: the outer training set is passed as context. TabPFN v2 is designed for
<= 10,000 context rows; on a CPU the cost grows quadratically with context size, so the context is a stratified
subsample (equal share per tower) of `tabpfn_context` rows. Weights: Prior-Labs/TabPFN-v2-reg (openly published).

NOTE (2026-12-14): on the project laptop (Intel i5-4200U, 2 cores, 11.7 GB RAM, no GPU) a single outer split
did not finish within 11 min even with a 1,000-row context, i.e. the 52 outer splits are not feasible here.
The script is meant to be run on a CUDA machine (device 'auto' picks the GPU); its OOF file is picked up
automatically by p3_05_evaluate. Run: python src/phase3/p3_03_tabpfn.py   [--quick] [--tiers T3] [--force]
Each (scenario, tier) is checkpointed in data/processed/phase3/parts/ (resume after interruption).
Output: data/processed/phase3/oof_TabPFN.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import get_logger, load_config, resolve  # noqa: E402
from src.utils.ml import design_matrix, merge_parts, outer_splits, part_files, run_settings  # noqa: E402


def stratified_context(ft_tr: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Positional indices: about n rows with an equal quota per tower (all rows of towers below the quota)."""
    if n >= len(ft_tr):
        return np.arange(len(ft_tr))
    rng = np.random.default_rng(seed)
    groups = ft_tr.groupby("Site_ID").indices
    quota = max(1, n // len(groups))
    idx = np.concatenate([rng.choice(v, min(len(v), quota), replace=False) for v in groups.values()])
    rest = np.setdiff1d(np.arange(len(ft_tr)), idx)
    if len(idx) < n and len(rest):
        idx = np.concatenate([idx, rng.choice(rest, min(len(rest), n - len(idx)), replace=False)])
    return idx


def main(device: str = "auto", tiers=None, scenarios=None, quick=False, force=False) -> None:
    import torch
    from tabpfn import TabPFNRegressor
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config()
    p3 = cfg["phase3"]
    st = run_settings(p3, quick)
    log = get_logger("p3_03_tabpfn", cfg)
    d3, tabs = resolve(p3["data_dir"]), resolve(p3["out_dir"]) / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    ft = pd.read_parquet(d3 / "features.parquet")
    cats = {c: sorted(ft[c].astype(str).unique()) for c in ["cluster", "IGBP", "water_input"]}
    y = ft["ET"].to_numpy(float)
    n_ctx = 500 if quick else p3["tabpfn_context"]
    log.info("TabPFN | device %s | context %d | estimators %d | quick=%s", device, n_ctx, p3["tabpfn_estimators"], quick)
    if device == "cpu" and not quick:
        log.warning("TabPFN on CPU is very slow (> 10 min per split on a laptop); a CUDA GPU is recommended.")
    for sc in scenarios or st["scenarios"]:
        for tier in tiers or st["tiers"]:
            f_oof, f_info = part_files(d3, "TabPFN", sc, tier, quick)
            if f_oof.exists() and not force:
                log.info("skip TabPFN %s %s (checkpoint exists)", sc, tier)
                continue
            X = design_matrix(ft, tier, one_hot=True, categories=cats).to_numpy("float32")
            rows, info = [], []
            for k, (sid, tr, te) in enumerate(outer_splits(ft, sc)):
                if st["max_splits"] is not None and k >= st["max_splits"]:
                    break
                t0 = time.time()
                ctx = tr[stratified_context(ft.iloc[tr].reset_index(drop=True), n_ctx, cfg["random_seed"])]
                m = TabPFNRegressor(device=device, n_estimators=p3["tabpfn_estimators"],
                                    ignore_pretraining_limits=True, random_state=cfg["random_seed"])
                m.fit(X[ctx], y[ctx])
                pred = np.concatenate([m.predict(X[te[j:j + 512]]) for j in range(0, len(te), 512)])
                rows.append(ft.iloc[te][["Site_ID", "year", "month"]].assign(
                    scenario=sc, tier=tier, split=sid, model="TabPFN", ET_pred=pred.astype("float32")))
                rmse = float(np.sqrt(np.mean((pred - y[te]) ** 2)))
                info.append({"model": "TabPFN", "scenario": sc, "tier": tier, "split": sid, "context": len(ctx),
                             "n_test": len(te), "rmse_test": rmse, "seconds": round(time.time() - t0, 1)})
                log.info("TabPFN %s %s %s: context=%d test=%d rmse=%.2f (%.0f s)", sc, tier, sid, len(ctx), len(te),
                         rmse, time.time() - t0)
            pd.concat(rows, ignore_index=True).to_parquet(f_oof, index=False)
            pd.DataFrame(info).to_csv(f_info, index=False)
    merge_parts(d3, tabs, "TabPFN", "tabpfn_runs", quick)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tiers", nargs="*")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(a.device, a.tiers, a.scenarios, a.quick, a.force)
