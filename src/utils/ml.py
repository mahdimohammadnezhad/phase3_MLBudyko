"""Shared helpers for the data-driven models (Phase 3) and the hybrids (Phase 4).

* Data tiers (inputs available to a model; every tier T1-T3 is computable from ISIMIP3b, so T3 models can be
  used for projections; T4 adds tower metadata that is fixed in time but not climate-derived):
    T1  precipitation and temperature only (+ temperature-based Hargreaves PET, calendar, latitude)
    T2  T1 + shortwave radiation (+ Priestley-Taylor PET)
    T3  all ISIMIP3a variables (+ PM PET, snow model, CO2, climate descriptors, elevation, Phase-1 cluster)
    T4  T3 + land cover (IGBP), water-input class (irrigated / wetland / natural), canopy height, soil texture
* Cross-validation splits identical to Phase 2 (folds.csv / temporal_blocks.csv), so that out-of-fold (OOF)
  predictions of Phases 2-3 refer to exactly the same test rows and can be stacked in Phase 4 without leakage:
    spatial_global  10 folds, towers grouped by ISIMIP 0.5 deg cell ('ungauged tower')
    temporal        3 contiguous year blocks per tower ('gauged tower'); training rows that share the
                    (grid cell, year) of any test row are removed (co-located towers see identical forcing).
* Inner splits for tuning / early stopping are always grouped by grid cell inside the outer training set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

TIERS = ["T1", "T2", "T3", "T4"]
SCENARIOS = ["temporal", "spatial_global"]

# ---------------------------------------------------------------- dynamic (monthly) variables per tier
DYN = {
    "T1": ["P_isi", "T_isi", "pet_hs", "m_sin", "m_cos"],
    "T2": ["Rs_isi", "pet_pt"],
    "T3": ["VPD_isi", "RH_isi", "u2_isi", "Psnow_isi", "W_isi", "SWE_end", "pet_pm", "pet_pm_co2", "CO2"],
}
# antecedent-condition features for tabular models (sequence models see the raw 12-month window instead)
LAGS = {
    "T1": ["P_isi_l1", "P_isi_l2", "P_isi_l3", "P_isi_s3", "P_isi_s6", "P_isi_s12", "T_isi_l1", "pet_hs_s12"],
    "T2": ["Rs_isi_l1"],
    "T3": ["W_isi_l1", "W_isi_s3", "W_isi_s6", "pet_pm_s12", "AI_s12", "VPD_isi_l1"],
}
# static attributes per tier
STAT = {
    "T1": ["LAT", "P_clim", "T_mean", "T_amp", "SI_P"],
    "T2": ["Rs_mean"],
    "T3": ["AI_clim", "PET_clim", "fs", "r_P_PET", "VPD_mean", "ELEV", "LON"],
    "T4": ["HEIGHTC", "SAND", "CLAY"],
}
CAT_T3 = ["cluster"]
CAT_T4 = ["IGBP", "water_input"]


def _cum(d: dict, tier: str) -> list[str]:
    out = []
    for t in TIERS[: TIERS.index(tier) + 1]:
        out += d.get(t, [])
    return out


def dyn_cols(tier: str) -> list[str]:
    return _cum(DYN, tier)


def stat_cols(tier: str) -> list[str]:
    return _cum(STAT, tier)


def cat_cols(tier: str) -> list[str]:
    return (CAT_T3 if tier in ("T3", "T4") else []) + (CAT_T4 if tier == "T4" else [])


def tab_cols(tier: str) -> list[str]:
    """Numerical columns of the tabular design matrix (categoricals handled separately)."""
    return dyn_cols(tier) + _cum(LAGS, tier) + stat_cols(tier)


def design_matrix(df: pd.DataFrame, tier: str, one_hot: bool = True, categories: dict | None = None) -> pd.DataFrame:
    """Tabular design matrix. one_hot=True expands categoricals with fixed category lists (stable columns across
    folds); one_hot=False returns pandas 'category' dtype (LightGBM / CatBoost native handling)."""
    X = df[tab_cols(tier)].astype("float32").copy()
    for c in cat_cols(tier):
        cats = (categories or {}).get(c, sorted(df[c].astype(str).unique()))
        v = pd.Categorical(df[c].astype(str), categories=cats)
        if one_hot:
            for k in cats:
                X[f"{c}={k}"] = (v == k).astype("float32")
        else:
            X[c] = v
    return X


# ---------------------------------------------------------------- cross-validation splits
def outer_splits(mt: pd.DataFrame, scenario: str):
    """Yield (split_id, train_index, test_index) over the positional index of `mt`."""
    if scenario == "spatial_global":
        for k in sorted(mt["fold"].unique()):
            yield f"fold{int(k)}", np.where(mt["fold"] != k)[0], np.where(mt["fold"] == k)[0]
    elif scenario == "temporal":
        cy = mt["cell"].astype(str) + "|" + mt["year"].astype(str)
        for b in sorted(mt["tblock"].dropna().unique()):
            te = np.where(mt["tblock"] == b)[0]
            blocked = set(cy.iloc[te])
            tr = np.where((mt["tblock"] != b) & ~cy.isin(blocked))[0]
            yield f"block{int(b)}", tr, te
    else:
        raise ValueError(scenario)


def inner_splits(mt_train: pd.DataFrame, n: int = 3, seed: int = 0):
    """Grouped (by grid cell) inner folds inside an outer training set; positional indices."""
    groups = mt_train["cell"].values
    gkf = GroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(gkf.split(np.zeros(len(mt_train)), groups=groups))


def inner_holdout(mt_train: pd.DataFrame, frac: float = 0.15, seed: int = 0):
    """Single grouped hold-out (early stopping of neural networks)."""
    rng = np.random.default_rng(seed)
    cells = mt_train["cell"].unique()
    val_cells = set(rng.choice(cells, max(1, int(round(frac * len(cells)))), replace=False))
    v = mt_train["cell"].isin(val_cells).values
    return np.where(~v)[0], np.where(v)[0]


# ---------------------------------------------------------------- run settings, checkpoints (resume after interruption)
QUICK = {"tiers": ["T1"], "scenarios": ["temporal"], "optuna_trials": 2, "inner_folds": 2, "nn_seeds": [0],
         "nn_max_epochs": 3, "nn_patience": 2, "max_splits": 1}


def run_settings(p3: dict, quick: bool = False) -> dict:
    """Phase-3 settings; quick=True is a smoke test (minutes) whose results go to a separate folder."""
    s = {k: p3[k] for k in ["tiers", "scenarios", "optuna_trials", "inner_folds", "nn_seeds", "nn_max_epochs",
                            "nn_patience"]}
    s["max_splits"] = None
    if quick:
        s.update(QUICK)
    return s


def parts_dir(d3, quick: bool = False):
    """Folder of the per (model, scenario, tier) checkpoint files."""
    p = d3 / ("quick" if quick else "parts")
    p.mkdir(parents=True, exist_ok=True)
    return p


def part_files(d3, model: str, scenario: str, tier: str, quick: bool = False):
    stem = f"{model}__{scenario}__{tier}"
    p = parts_dir(d3, quick)
    return p / f"oof_{stem}.parquet", p / f"info_{stem}.csv"


def merge_parts(d3, tabs, model: str, info_name: str, quick: bool = False) -> int:
    """Concatenate all checkpoint files of a model into oof_<model>.parquet and tables/<info_name>_<model>.csv."""
    p = parts_dir(d3, quick)
    oofs = sorted(p.glob(f"oof_{model}__*.parquet"))
    if not oofs:
        return 0
    target = p if quick else d3
    pd.concat([pd.read_parquet(f) for f in oofs], ignore_index=True).to_parquet(target / f"oof_{model}.parquet",
                                                                               index=False)
    infos = sorted(p.glob(f"info_{model}__*.csv"))
    if infos:
        tdir = p if quick else tabs
        pd.concat([pd.read_csv(f) for f in infos], ignore_index=True).to_csv(tdir / f"{info_name}_{model}.csv",
                                                                            index=False)
    return len(oofs)
