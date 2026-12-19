"""Phase 3 - Step 1: feature table and sequence tensors for the data-driven models.

Inputs : data/processed/phase2/model_table.parquet (valid tower-months, folds, temporal blocks, static attributes)
         data/processed/phase2/forcing_monthly.parquet (continuous 1991-2019 ISIMIP3a forcing, 252 cells)
Outputs (data/processed/phase3/):
  features.parquet  one row per valid ET_mds tower-month: target, CV keys, dynamic forcing, antecedent features
                    (lags / running sums computed on the *continuous* forcing, so gaps in the tower record do not
                    break them), static attributes
  sequences.npz     X[n, 12, v] = the 12 months ending at the target month for all dynamic variables (months
                    before 1991-01 are filled with the site's monthly climatology), plus column names
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import get_logger, load_config, resolve  # noqa: E402
from src.utils.ml import dyn_cols  # noqa: E402

SEQ_LEN = 12


def main() -> None:
    cfg = load_config()
    log = get_logger("p3_01_features", cfg)
    d2, d3 = resolve(cfg["phase2"]["data_dir"]), resolve(cfg["phase3"]["data_dir"])
    d3.mkdir(parents=True, exist_ok=True)
    tgt = cfg["targets"]["primary"]

    fm = pd.read_parquet(d2 / "forcing_monthly.parquet").sort_values(["Site_ID", "year", "month"]).reset_index(drop=True)
    fm["m_sin"] = np.sin(2 * np.pi * (fm["month"] - 0.5) / 12).astype("float32")
    fm["m_cos"] = np.cos(2 * np.pi * (fm["month"] - 0.5) / 12).astype("float32")
    g = fm.groupby("Site_ID", sort=False)
    for v in ["P_isi", "T_isi", "Rs_isi", "W_isi", "VPD_isi"]:
        fm[f"{v}_l1"] = g[v].shift(1)
    fm["P_isi_l2"], fm["P_isi_l3"] = g["P_isi"].shift(2), g["P_isi"].shift(3)
    for v, ws in [("P_isi", (3, 6, 12)), ("W_isi", (3, 6)), ("pet_pm", (12,)), ("pet_hs", (12,))]:
        for w in ws:  # running sums of the w months *before* the target month (antecedent storage proxy)
            fm[f"{v}_s{w}"] = g[v].transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=w).sum())
    fm["AI_s12"] = fm["pet_pm_s12"] / fm["P_isi_s12"].clip(lower=1.0)

    mt = pd.read_parquet(d2 / "model_table.parquet")
    mt = mt[mt[f"valid_{tgt}"]].copy()
    keep = ["Site_ID", "basin", "year", "month", "date", tgt, "ET_corr", "valid_ET_corr", "qc_class", "cluster",
            "IGBP", "water_input", "water_subsidized", "cell", "fold", "tblock", "LAT", "LON", "ELEV", "SAND",
            "CLAY", "HEIGHTC", "AI_clim", "P_clim", "PET_clim", "T_mean", "T_amp", "fs", "SI_P", "r_P_PET",
            "Rs_mean", "VPD_mean"]
    ft = mt[keep].rename(columns={tgt: "ET"}).merge(fm, on=["Site_ID", "year", "month"], how="left")
    ft["natural"] = (ft["water_input"] == "natural/rainfed") & ~ft["water_subsidized"].fillna(False).astype(bool)
    ft = ft.sort_values(["Site_ID", "year", "month"]).reset_index(drop=True)
    ft.to_parquet(d3 / "features.parquet", index=False)

    # ---------------- 12-month input windows for the sequence models
    dyn = dyn_cols("T3")
    sites = fm["Site_ID"].unique()
    T = len(fm) // len(sites)
    arr = fm[dyn].to_numpy("float32").reshape(len(sites), T, len(dyn))
    clim = fm.groupby(["Site_ID", "month"], sort=False)[dyn].mean()
    pad = np.stack([clim.loc[s].reindex(range(1, 13)).to_numpy("float32") for s in sites])  # (site, 12, v)
    full = np.concatenate([pad, arr], axis=1)  # index 12 = 1991-01 (pad months Jan..Dec stand in for 1990)
    sidx = pd.Series(range(len(sites)), index=sites)
    si = sidx.loc[ft["Site_ID"]].to_numpy()
    ti = (ft["year"].to_numpy() - 1991) * 12 + ft["month"].to_numpy() - 1 + 12
    X = np.stack([full[si, ti - SEQ_LEN + 1 + k] for k in range(SEQ_LEN)], axis=1)
    assert np.allclose(X[:, -1, dyn.index("P_isi")], ft["P_isi"].to_numpy(), equal_nan=True)
    np.savez_compressed(d3 / "sequences.npz", X=X, cols=np.array(dyn))

    log.info("Features: %d tower-months, %d towers, %d columns; sequences %s", len(ft), ft["Site_ID"].nunique(),
             ft.shape[1], X.shape)
    log.info("Missing antecedent features (first months of 1991): %d rows", int(ft["P_isi_s12"].isna().sum()))


if __name__ == "__main__":
    main()
