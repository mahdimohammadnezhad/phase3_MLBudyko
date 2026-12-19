"""Phase 3 - Step 6: what do the data-driven models learn? SHAP attribution of LightGBM (tiers T3 and T4).

A LightGBM model per tier is refitted on *all* valid tower-months with the median of the hyper-parameters selected
in the nested CV (spatial_global scenario); exact TreeSHAP values come from LightGBM (pred_contrib=True).
This is a descriptive analysis of the fitted relationship (not a skill estimate).
Outputs (outputs/phase3/tables): shap_importance.csv (mean |SHAP| per feature and cluster),
         shap_groups.csv (per feature group), data/processed/phase3/shap_T4.parquet (row-level values, top features)
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import get_logger, load_config, resolve  # noqa: E402
from src.utils.ml import LAGS, design_matrix  # noqa: E402

ANTECEDENT = {c for v in LAGS.values() for c in v} | {"SWE_end"}

GROUPS = [
    ("Seasonality", lambda c: c in ("m_sin", "m_cos")),
    ("Land surface (T4)", lambda c: c.startswith(("IGBP=", "water_input=")) or c in ("HEIGHTC", "SAND", "CLAY")),
    ("Antecedent water/energy", lambda c: c in ANTECEDENT),
    ("Current water input", lambda c: c in ("P_isi", "W_isi", "Psnow_isi")),
    ("Current energy/atmospheric demand", lambda c: c in ("T_isi", "Rs_isi", "pet_hs", "pet_pt", "pet_pm",
                                                          "pet_pm_co2", "VPD_isi", "RH_isi", "u2_isi", "CO2")),
    ("Climate & location (static)", lambda c: True),
]


def group_of(c: str) -> str:
    for g, f in GROUPS:
        if f(c):
            return g
    return "other"


def main() -> None:
    cfg = load_config()
    p3 = cfg["phase3"]
    log = get_logger("p3_06_interpret", cfg)
    d3, tabs = resolve(p3["data_dir"]), resolve(p3["out_dir"]) / "tables"
    ft = pd.read_parquet(d3 / "features.parquet")
    hp = pd.read_csv(tabs / "hparams_LGBM.csv")
    cats = {c: sorted(ft[c].astype(str).unique()) for c in ["cluster", "IGBP", "water_input"]}
    y = ft["ET"].to_numpy(float)
    imp_rows = []
    for tier in ["T3", "T4"]:
        h = hp[(hp["scenario"] == "spatial_global") & (hp["tier"] == tier)]
        params = {"learning_rate": h["learning_rate"].median(), "num_leaves": int(h["num_leaves"].median()),
                  "min_child_samples": int(h["min_child_samples"].median()),
                  "colsample_bytree": h["colsample_bytree"].median(), "subsample": h["subsample"].median(),
                  "reg_lambda": h["reg_lambda"].median()}
        X = design_matrix(ft, tier, one_hot=True, categories=cats)
        m = lgb.LGBMRegressor(n_estimators=int(h["n_trees"].median()), bagging_freq=1, random_state=cfg["random_seed"],
                              n_jobs=4, verbose=-1, **params).fit(X, y)
        sv = m.predict(X, pred_contrib=True)[:, :-1]
        S = pd.DataFrame(np.abs(sv), columns=X.columns)
        S["cluster"] = ft["cluster"].values
        a = S.drop(columns="cluster").mean().rename("mean_abs_shap").to_frame().assign(cluster="all")
        c = S.groupby("cluster").mean().stack().rename("mean_abs_shap").reset_index(level=0)
        for d in (a.reset_index(names="feature"), c.reset_index(names="feature")):
            imp_rows.append(d.assign(tier=tier))
        if tier == "T4":
            top = a["mean_abs_shap"].sort_values(ascending=False).index[:12]
            out = pd.DataFrame(sv[:, [X.columns.get_loc(t) for t in top]], columns=[f"shap_{t}" for t in top])
            out = pd.concat([ft[["Site_ID", "year", "month", "cluster", "ET"]].reset_index(drop=True),
                             X[top].reset_index(drop=True), out], axis=1)
            out.to_parquet(d3 / "shap_T4.parquet", index=False)
        log.info("%s top features:\n%s", tier, a["mean_abs_shap"].sort_values(ascending=False).head(12).round(2).to_string())
    imp = pd.concat(imp_rows, ignore_index=True)
    imp["cluster"] = imp["cluster"].astype(str)
    imp["group"] = imp["feature"].map(group_of)
    imp.to_csv(tabs / "shap_importance.csv", index=False, float_format="%.4f")
    grp = imp.groupby(["tier", "cluster", "group"])["mean_abs_shap"].sum().reset_index()
    grp["share"] = grp["mean_abs_shap"] / grp.groupby(["tier", "cluster"])["mean_abs_shap"].transform("sum")
    grp.to_csv(tabs / "shap_groups.csv", index=False, float_format="%.4f")
    log.info("Feature-group shares (T4, all):\n%s",
             grp[(grp["tier"] == "T4") & (grp["cluster"] == "all")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
