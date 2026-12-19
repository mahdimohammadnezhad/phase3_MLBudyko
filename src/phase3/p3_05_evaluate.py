"""Phase 3 - Step 5: skill of the data-driven models and comparison with the Budyko family on identical rows.

* Per tower (>= 12 valid months) KGE, NSE, PBIAS, RMSE, R2 for every model x scenario x data tier
  (scenario 'temporal' is evaluated on towers with >= 2 years, as in Phase 2).
* Budyko references (Phase 2 OOF, same test rows): Greve-monthly-W and DWBM-W, scenario 'temporal' (gauged) and
  'spatial_global' (ungauged, global parameters, same folds as the ML models) plus 'spatial_cluster' for context.
* Paired comparison with the best Budyko model per tower: median dKGE, share of towers improved, Wilcoxon
  signed-rank test (two-sided) - overall and per Phase-1 cluster.
* Value of data: change of median tower KGE from tier to tier.
* NGBoost: probabilistic skill - coverage of the central 50 / 90 % intervals, CRPS (Gaussian closed form),
  compared with the CRPS of the deterministic prediction (= MAE).
Outputs (outputs/phase3/tables): ml_skill_sites.csv, ml_skill_summary.csv, ml_vs_budyko.csv, ml_tier_gain.csv,
         ngboost_probabilistic.csv; data/processed/phase3/oof_ml.parquet (all OOF predictions, long format)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import get_logger, load_config, resolve  # noqa: E402
from src.utils.metrics import score_frame  # noqa: E402
from src.utils.ml import merge_parts  # noqa: E402

MIN_MONTHS = 12
KEYS = ["Site_ID", "year", "month"]
BUDYKO_REF = ["Greve-monthly-W", "DWBM-W"]
MODEL_ORDER = ["Ridge", "LGBM", "XGB", "CatBoost", "NGBoost", "TabPFN", "MLP", "KAN", "LSTM", "EA-LSTM", "TCN",
               "Transformer"]
MODEL_CLASS = {"Ridge": "linear", "LGBM": "boosted trees", "XGB": "boosted trees", "CatBoost": "boosted trees",
               "NGBoost": "boosted trees", "TabPFN": "foundation", "MLP": "neural (tabular)",
               "KAN": "neural (tabular)", "LSTM": "neural (sequence)", "EA-LSTM": "neural (sequence)",
               "TCN": "neural (sequence)", "Transformer": "neural (sequence)"}


def remerge_parts(d3: Path, tabs: Path) -> None:
    """Rebuild oof_<model>.parquet from the checkpoint parts (parts copied together from several machines)."""
    info = {"TabPFN": "tabpfn_runs", "MLP": "nn_training", "KAN": "nn_training", "LSTM": "nn_training",
            "EA-LSTM": "nn_training", "TCN": "nn_training", "Transformer": "nn_training"}
    p = d3 / "parts"
    if not p.exists():
        return
    for m in sorted({f.name[4:].split("__")[0] for f in p.glob("oof_*__*.parquet")}):
        merge_parts(d3, tabs, m, info.get(m, "hparams"))


def load_oof(d3: Path) -> pd.DataFrame:
    fs = [f for f in sorted(d3.glob("oof_*.parquet")) if f.stem != "oof_ml"]
    oof = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return oof


def med(g: pd.DataFrame) -> pd.Series:
    return pd.Series({"n_sites": len(g), "KGE_median": g["KGE"].median(), "KGE_q25": g["KGE"].quantile(0.25),
                      "KGE_q75": g["KGE"].quantile(0.75), "NSE_median": g["NSE"].median(),
                      "PBIAS_median": g["PBIAS"].median(), "RMSE_median": g["RMSE"].median(),
                      "R2_median": g["R2"].median(), "share_KGE_gt_0": (g["KGE"] > 0).mean()})


def main() -> None:
    cfg = load_config()
    log = get_logger("p3_05_evaluate", cfg)
    p3 = cfg["phase3"]
    d2, d3 = resolve(cfg["phase2"]["data_dir"]), resolve(p3["data_dir"])
    tabs = resolve(p3["out_dir"]) / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    ft = pd.read_parquet(d3 / "features.parquet")
    base = ft[KEYS + ["ET", "cluster", "natural", "tblock"]]

    remerge_parts(d3, tabs)
    oof = load_oof(d3)
    oof.to_parquet(d3 / "oof_ml.parquet", index=False)
    log.info("OOF rows: %d; models: %s", len(oof), sorted(oof["model"].unique()))

    # Budyko references on the same rows (Phase 2 OOF; non-parametric 'none' scenario not needed here)
    bud = pd.read_parquet(d2 / "oof_budyko.parquet")
    bud = bud[bud["model"].isin(BUDYKO_REF) & bud["scenario"].isin(["temporal", "spatial_global", "spatial_cluster"])]
    bud = bud.assign(tier="Budyko")

    allp = pd.concat([oof[KEYS + ["scenario", "tier", "model", "ET_pred"]],
                      bud[KEYS + ["scenario", "tier", "model", "ET_pred"]]], ignore_index=True)
    rows = []
    for sc, ev in [("temporal", base[base["tblock"].notna()]), ("spatial_global", base),
                   ("spatial_cluster", base)]:
        j = ev.merge(allp[allp["scenario"] == sc], on=KEYS, how="inner")
        ss = score_frame(j, "ET", "ET_pred", ["scenario", "tier", "model", "Site_ID"])
        rows.append(ss[ss["n"] >= MIN_MONTHS])
    sites = pd.concat(rows, ignore_index=True).merge(base.groupby("Site_ID")[["cluster", "natural"]].first(),
                                                     on="Site_ID")
    sites.to_csv(tabs / "ml_skill_sites.csv", index=False, float_format="%.4f")

    summ = []
    for subset, s in [("all", sites), ("natural", sites[sites["natural"]])]:
        a = s.groupby(["scenario", "tier", "model"]).apply(med, include_groups=False).reset_index()
        c = s.groupby(["scenario", "tier", "model", "cluster"]).apply(med, include_groups=False).reset_index()
        summ += [a.assign(subset=subset, cluster="all"), c.assign(subset=subset)]
    summ = pd.concat(summ, ignore_index=True)
    summ["class"] = summ["model"].map(MODEL_CLASS).fillna("Budyko")
    summ.to_csv(tabs / "ml_skill_summary.csv", index=False, float_format="%.4f")

    # ---------------- paired comparison with the best Budyko model (Greve-monthly-W), same towers
    cmp_rows = []
    ref = sites[sites["model"] == "Greve-monthly-W"][["scenario", "Site_ID", "KGE"]].rename(columns={"KGE": "KGE_ref"})
    ml = sites[sites["tier"] != "Budyko"]
    for ref_sc, ml_sc in [("temporal", "temporal"), ("spatial_global", "spatial_global"),
                          ("spatial_cluster", "spatial_global")]:
        r = ref[ref["scenario"] == ref_sc].drop(columns="scenario")
        m = ml[ml["scenario"] == ml_sc].merge(r, on="Site_ID")
        m["dKGE"] = m["KGE"] - m["KGE_ref"]
        for (tier, model), g in m.groupby(["tier", "model"]):
            for cl, gg in [("all", g)] + list(g.groupby("cluster")):
                p = wilcoxon(gg["dKGE"]).pvalue if len(gg) >= 6 and gg["dKGE"].abs().sum() > 0 else np.nan
                cmp_rows.append({"ml_scenario": ml_sc, "budyko_reference": f"Greve-monthly-W ({ref_sc})",
                                 "tier": tier, "model": model, "cluster": cl, "n_sites": len(gg),
                                 "KGE_ml": gg["KGE"].median(), "KGE_budyko": gg["KGE_ref"].median(),
                                 "dKGE_median": gg["dKGE"].median(), "share_improved": (gg["dKGE"] > 0).mean(),
                                 "wilcoxon_p": p})
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(tabs / "ml_vs_budyko.csv", index=False, float_format="%.4f")

    # ---------------- value of additional data (tier gains, median over towers of paired differences)
    gains = []
    for (sc, model), g in ml.groupby(["scenario", "model"]):
        w = g.pivot_table(index="Site_ID", columns="tier", values="KGE")
        for a, b in [("T1", "T2"), ("T2", "T3"), ("T3", "T4"), ("T1", "T4")]:
            if a in w and b in w:
                d = (w[b] - w[a]).dropna()
                gains.append({"scenario": sc, "model": model, "from": a, "to": b, "n_sites": len(d),
                              "dKGE_median": d.median(), "dKGE_mean": d.mean(), "share_improved": (d > 0).mean(),
                              "wilcoxon_p": wilcoxon(d).pvalue if len(d) >= 6 and d.abs().sum() > 0 else np.nan})
    pd.DataFrame(gains).to_csv(tabs / "ml_tier_gain.csv", index=False, float_format="%.4f")

    # ---------------- NGBoost probabilistic skill
    if "ET_sd" in oof.columns and oof["ET_sd"].notna().any():
        ng = oof[oof["model"] == "NGBoost"].merge(base, on=KEYS)
        ng = ng[(ng["scenario"] != "temporal") | ng["tblock"].notna()]
        z = (ng["ET"] - ng["ET_pred"]) / ng["ET_sd"]
        ng["in50"], ng["in90"] = z.abs() <= norm.ppf(0.75), z.abs() <= norm.ppf(0.95)
        ng["crps"] = ng["ET_sd"] * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        ng["ae"] = (ng["ET"] - ng["ET_pred"]).abs()
        pr = (ng.groupby(["scenario", "tier"]).agg(n=("ET", "size"), coverage50=("in50", "mean"),
                                                   coverage90=("in90", "mean"), CRPS=("crps", "mean"),
                                                   MAE=("ae", "mean"), mean_sd=("ET_sd", "mean")).reset_index())
        pr["CRPS_skill_vs_MAE"] = 1 - pr["CRPS"] / pr["MAE"]
        pc = (ng.groupby(["scenario", "tier", "cluster"]).agg(n=("ET", "size"), coverage90=("in90", "mean"),
                                                              CRPS=("crps", "mean")).reset_index())
        pd.concat([pr.assign(cluster="all"), pc]).to_csv(tabs / "ngboost_probabilistic.csv", index=False,
                                                         float_format="%.4f")
        log.info("NGBoost probabilistic skill:\n%s", pr.round(3).to_string(index=False))

    top = summ[(summ["subset"] == "all") & (summ["cluster"] == "all")]
    log.info("Median tower KGE (all towers):\n%s",
             top.pivot_table(index="model", columns=["scenario", "tier"], values="KGE_median").round(2).to_string())


if __name__ == "__main__":
    main()
