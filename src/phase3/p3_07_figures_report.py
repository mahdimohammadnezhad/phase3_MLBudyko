"""Phase 3 - Step 7: figures and auto-generated Phase 3 report.

  F3_1_skill_overview.png      median tower KGE of every model x data tier, gauged and ungauged, Budyko references
  F3_2_cluster_gain.png        dKGE of the data-driven models over Greve-monthly-W per cluster (ungauged, T3 and T4)
  F3_3_tier_value.png          value of data: median tower KGE vs data tier per model, gauged / ungauged
  F3_4_tower_scatter.png       tower KGE: best Budyko vs best data-driven model (ungauged, T3), by cluster
  F3_5_shap_groups.png         share of LightGBM SHAP attribution per feature group and cluster (T4)
  F3_6_seasonal_cycles.png     observed vs modelled mean seasonal cycle at representative towers (ungauged)
  F3_7_ngboost_reliability.png NGBoost interval coverage per tier and cluster
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.phase3.p3_05_evaluate import MODEL_CLASS, MODEL_ORDER  # noqa: E402
from src.utils.config import get_logger, load_config, resolve  # noqa: E402

CAT = ["#257de0", "#f47230", "#00b894"]          # same palette as Phases 0-2 (p0_06_figures_report)
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.titlesize": 10, "axes.titleweight": "bold",
})


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r.values) + " |")
    return "\n".join(lines)


DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f4a3a3", "#efefef", "#84b9f3", "#1b64be"])
SCEN_LABEL = {"temporal": "Gauged tower (temporal block CV)", "spatial_global": "Ungauged tower (spatial CV)"}
TIERS = ["T1", "T2", "T3", "T4"]
CLASS_COL = {"linear": NEUTRAL, "boosted trees": CAT[0], "foundation": "#8e44ad", "neural (tabular)": CAT[2],
             "neural (sequence)": CAT[1]}


def models_present(summ):
    return [m for m in MODEL_ORDER if m in set(summ["model"])]


def fig_overview(summ, out):
    s = summ[(summ["subset"] == "all") & (summ["cluster"] == "all")]
    models = models_present(s)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, sc in zip(axes, ["temporal", "spatial_global"]):
        y = np.arange(len(models))
        for k, (t, mk) in enumerate(zip(TIERS, ["o", "s", "D", "^"])):
            v = s[(s["scenario"] == sc) & (s["tier"] == t)].set_index("model")["KGE_median"].reindex(models)
            ax.scatter(v.values, y + (k - 1.5) * 0.16, marker=mk, s=26, label=t, zorder=3,
                       color=["#cce3fd", "#84b9f3", "#338ced", "#0e3d7e"][k], edgecolor="white", lw=0.4)
        refs = s[(s["tier"] == "Budyko") & (s["scenario"] == sc)].set_index("model")["KGE_median"]
        for (mname, v), ls in zip(refs.items(), ["-", "--"]):
            ax.axvline(v, color=CAT[1], ls=ls, lw=1.2, label=f"{mname} ({v:.2f})")
        if sc == "spatial_global":
            rc = s[(s["tier"] == "Budyko") & (s["scenario"] == "spatial_cluster") & (s["model"] == "Greve-monthly-W")]
            if len(rc):
                ax.axvline(rc["KGE_median"].iloc[0], color=CAT[1], ls=":", lw=1.2,
                           label=f"Greve-monthly-W, cluster par. ({rc['KGE_median'].iloc[0]:.2f})")
        ax.set_yticks(y); ax.set_yticklabels(models)
        ax.set_title(SCEN_LABEL[sc], loc="left"); ax.set_xlabel("Median tower KGE (monthly ET)")
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3); ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(out / "F3_1_skill_overview.png"); plt.close(fig)


def fig_cluster_gain(cmp, out):
    c = cmp[(cmp["ml_scenario"] == "spatial_global") & (cmp["budyko_reference"].str.contains("spatial_cluster"))
            & (cmp["cluster"] != "all")].copy()
    c["cluster"] = c["cluster"].astype(int)
    models = [m for m in MODEL_ORDER if m in set(c["model"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, t in zip(axes, ["T3", "T4"]):
        p = c[c["tier"] == t].pivot(index="model", columns="cluster", values="dKGE_median").reindex(models)
        im = ax.imshow(p.values, cmap=DIV, vmin=-0.5, vmax=0.5, aspect="auto")
        pv = c[c["tier"] == t].pivot(index="model", columns="cluster", values="wilcoxon_p").reindex(models)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = p.values[i, j]
                if np.isfinite(v):
                    star = "*" if pv.values[i, j] < 0.05 else ""
                    ax.text(j, i, f"{v:+.2f}{star}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(v) > 0.35 else TEXT)
        ax.set_xticks(range(p.shape[1])); ax.set_xticklabels([f"C{k}" for k in p.columns])
        ax.set_yticks(range(p.shape[0])); ax.set_yticklabels(p.index)
        ax.set_title(f"Tier {t}: ΔKGE vs Greve (cluster parameters)", loc="left"); ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01).set_label("Median tower ΔKGE (* Wilcoxon p < 0.05)")
    fig.savefig(out / "F3_2_cluster_gain.png"); plt.close(fig)


def fig_tiers(summ, out):
    s = summ[(summ["subset"] == "all") & (summ["cluster"] == "all") & (summ["tier"].isin(TIERS))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, sc in zip(axes, ["temporal", "spatial_global"]):
        for m in models_present(s):
            v = s[(s["scenario"] == sc) & (s["model"] == m)].set_index("tier")["KGE_median"].reindex(TIERS)
            col = CLASS_COL[MODEL_CLASS[m]]
            ax.plot(range(4), v.values, marker="o", ms=3.5, color=col, lw=1.1, alpha=0.9)
            ax.text(3.06, v.values[-1], m, fontsize=6.5, color=col, va="center")
        ref = summ[(summ["subset"] == "all") & (summ["cluster"] == "all") & (summ["tier"] == "Budyko")
                   & (summ["scenario"] == sc) & (summ["model"] == "Greve-monthly-W")]["KGE_median"]
        if len(ref):
            ax.axhline(ref.iloc[0], color=CAT[1], ls="--", lw=1, label="Greve-monthly-W")
        ax.set_xticks(range(4)); ax.set_xticklabels(["T1\nP, T", "T2\n+ radiation", "T3\nall ISIMIP", "T4\n+ land cover"])
        ax.set_xlim(-0.2, 3.7); ax.set_title(SCEN_LABEL[sc], loc="left"); ax.legend(fontsize=7, loc="lower right")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Median tower KGE")
    hs = [plt.Line2D([], [], color=c, lw=2) for c in CLASS_COL.values()]
    fig.legend(hs, list(CLASS_COL), ncol=5, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "F3_3_tier_value.png"); plt.close(fig)


def fig_scatter(sites, summ, out, best_model):
    s = sites
    ref = s[(s["scenario"] == "spatial_cluster") & (s["model"] == "Greve-monthly-W")][["Site_ID", "KGE"]]
    ml = s[(s["scenario"] == "spatial_global") & (s["model"] == best_model) & (s["tier"] == "T3")]
    j = ml.merge(ref, on="Site_ID", suffixes=("", "_ref"))
    cl = sorted(j["cluster"].unique())
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for i, c in enumerate(cl):
        g = j[j["cluster"] == c]
        ax.scatter(g["KGE_ref"].clip(-1.5, 1), g["KGE"].clip(-1.5, 1), s=16, color=cmap(i), label=f"C{c}",
                   edgecolor="white", lw=0.3)
    ax.plot([-1.5, 1], [-1.5, 1], color=NEUTRAL, lw=0.8)
    ax.set_xlabel("KGE, Greve-monthly-W (cluster parameters)"); ax.set_ylabel(f"KGE, {best_model} T3")
    share = (j["KGE"] > j["KGE_ref"]).mean()
    ax.set_title(f"Ungauged towers: {share:.0%} improved (n = {len(j)})", loc="left")
    ax.legend(fontsize=7, ncol=2); ax.set_axisbelow(True)
    fig.savefig(out / "F3_4_tower_scatter.png"); plt.close(fig)


def fig_shap(grp, out):
    g = grp[grp["tier"] == "T4"].copy()
    order = ["Current water input", "Current energy/atmospheric demand", "Antecedent water/energy", "Seasonality",
             "Climate & location (static)", "Land surface (T4)"]
    p = g.pivot(index="cluster", columns="group", values="share").reindex(columns=order).fillna(0)
    idx = ["all"] + sorted([c for c in p.index if c != "all"], key=int)
    p = p.reindex(idx)
    cols = ["#338ced", "#f47230", "#84b9f3", "#9c9c9c", "#00b894", "#8e44ad"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    left = np.zeros(len(p))
    for c, col in zip(order, cols):
        ax.barh(range(len(p)), p[c].values, left=left, color=col, edgecolor="white", label=c)
        left += p[c].values
    ax.set_yticks(range(len(p))); ax.set_yticklabels(["All" if c == "all" else f"C{c}" for c in p.index])
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Share of mean |SHAP| (LightGBM, tier T4)")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18)); ax.grid(False)
    fig.savefig(out / "F3_5_shap_groups.png"); plt.close(fig)


def fig_cycles(ft, oof, bud, reps, models, out):
    k = int(ft["cluster"].max())
    ncol = (k + 1) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(3.3 * ncol, 5.6), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= k:
            ax.axis("off"); continue
        c = i + 1
        cand = reps[reps["cluster"] == c]["Site_ID"].tolist()
        site = next((s for s in cand if (ft["Site_ID"] == s).sum() >= 24), cand[0] if cand else None)
        d = ft[ft["Site_ID"] == site]
        if d.empty:
            ax.axis("off"); continue
        obs = d.groupby("month")["ET"].mean()
        ax.plot(obs.index, obs.values, color=TEXT, lw=2.4, label="observed (EC)")
        b = bud[(bud["Site_ID"] == site) & (bud["model"] == "Greve-monthly-W") & (bud["scenario"] == "spatial_cluster")]
        b = b.merge(d[["Site_ID", "year", "month"]]).groupby("month")["ET_pred"].mean()
        ax.plot(b.index, b.values, color=CAT[1], lw=1.5, ls="--", label="Greve (cluster par.)")
        for (m, t), col in zip(models, [CAT[0], CAT[2]]):
            g = oof[(oof["Site_ID"] == site) & (oof["model"] == m) & (oof["tier"] == t)
                    & (oof["scenario"] == "spatial_global")].groupby("month")["ET_pred"].mean()
            ax.plot(g.index, g.values, color=col, lw=1.5, label=f"{m} {t}")
        ax.set_title(f"C{c}: {site}", loc="left", fontsize=9)
        ax.set_xticks([1, 4, 7, 10]); ax.set_xticklabels(["J", "A", "J", "O"])
    axes[0, 0].set_ylabel("ET (mm month$^{-1}$)"); axes[1, 0].set_ylabel("ET (mm month$^{-1}$)")
    axes[0, 0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "F3_6_seasonal_cycles.png"); plt.close(fig)


def fig_ngb(pr, out):
    p = pr[pr["cluster"].astype(str) == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, sc in zip(axes, ["temporal", "spatial_global"]):
        v = p[p["scenario"] == sc].set_index("tier").reindex(TIERS)
        x = np.arange(4)
        ax.bar(x - 0.18, v["coverage50"], 0.34, color="#84b9f3", label="50 % interval")
        ax.bar(x + 0.18, v["coverage90"], 0.34, color=CAT[0], label="90 % interval")
        ax.axhline(0.5, color=NEUTRAL, ls="--", lw=0.8); ax.axhline(0.9, color=NEUTRAL, ls="--", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(TIERS); ax.set_ylim(0, 1)
        ax.set_title(SCEN_LABEL[sc], loc="left", fontsize=9); ax.set_ylabel("Empirical coverage")
        ax.legend(fontsize=7); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out / "F3_7_ngboost_reliability.png"); plt.close(fig)


def main() -> None:
    cfg = load_config()
    p3 = cfg["phase3"]
    log = get_logger("p3_07_figures_report", cfg)
    d2, d3, od = resolve(cfg["phase2"]["data_dir"]), resolve(p3["data_dir"]), resolve(p3["out_dir"])
    figd, tabs = od / "figures", od / "tables"
    figd.mkdir(parents=True, exist_ok=True)
    ft = pd.read_parquet(d3 / "features.parquet")
    oof = pd.read_parquet(d3 / "oof_ml.parquet")
    bud = pd.read_parquet(d2 / "oof_budyko.parquet")
    summ = pd.read_csv(tabs / "ml_skill_summary.csv")
    summ["cluster"] = summ["cluster"].astype(str)
    sites = pd.read_csv(tabs / "ml_skill_sites.csv")
    cmp = pd.read_csv(tabs / "ml_vs_budyko.csv")
    gain = pd.read_csv(tabs / "ml_tier_gain.csv")
    reps = pd.read_csv(resolve(cfg["phase1"]["out_dir"]) / "tables" / "representative_sites.csv")
    ngb_f = tabs / "ngboost_probabilistic.csv"
    shap_f = tabs / "shap_groups.csv"

    ov = summ[(summ["subset"] == "all") & (summ["cluster"] == "all")]
    ml_ov = ov[ov["tier"].isin(TIERS)]
    best_ung = ml_ov[(ml_ov["scenario"] == "spatial_global") & (ml_ov["tier"] == "T3")].sort_values("KGE_median").iloc[-1]["model"]
    seq_ml = ml_ov[(ml_ov["scenario"] == "spatial_global") & (ml_ov["tier"] == "T3")
                   & (ml_ov["model"].map(MODEL_CLASS) == "neural (sequence)")]
    best_seq = seq_ml.sort_values("KGE_median").iloc[-1]["model"] if len(seq_ml) else None

    fig_overview(summ, figd)
    fig_cluster_gain(cmp, figd)
    fig_tiers(summ, figd)
    fig_scatter(sites, summ, figd, best_ung)
    if shap_f.exists():
        fig_shap(pd.read_csv(shap_f, dtype={"cluster": str}), figd)
    fig_cycles(ft, oof, bud, reps, [(best_ung, "T3")] + ([(best_seq, "T3")] if best_seq else []), figd)
    if ngb_f.exists():
        fig_ngb(pd.read_csv(ngb_f), figd)

    # ---------------- tables for the report
    piv = ml_ov.pivot_table(index="model", columns=["scenario", "tier"], values="KGE_median")
    piv.columns = [f"{'gauged' if a == 'temporal' else 'ungauged'} {b}" for a, b in piv.columns]
    piv = piv.reindex([m for m in MODEL_ORDER if m in piv.index]).round(2).reset_index()
    refs = ov[ov["tier"] == "Budyko"].pivot_table(index="model", columns="scenario", values="KGE_median").round(2).reset_index()
    cm = cmp[(cmp["cluster"] == "all")]
    cm_ung = cm[cm["budyko_reference"].str.contains("spatial_cluster") & cm["tier"].isin(["T3", "T4"])]
    cm_g = cm[(cm["ml_scenario"] == "temporal") & cm["tier"].isin(["T3", "T4"])]
    fmt = lambda d: d[["tier", "model", "n_sites", "KGE_ml", "KGE_budyko", "dKGE_median", "share_improved",  # noqa: E731
                       "wilcoxon_p"]].sort_values(["tier", "dKGE_median"], ascending=[True, False])
    cl = cmp[(cmp["cluster"] != "all") & cmp["budyko_reference"].str.contains("spatial_cluster") & (cmp["tier"] == "T3")]
    cl_best = (cl.sort_values("dKGE_median", ascending=False).groupby("cluster").head(1)
               .sort_values("cluster")[["cluster", "model", "n_sites", "KGE_ml", "KGE_budyko", "dKGE_median",
                                        "share_improved", "wilcoxon_p"]])
    clg = cmp[(cmp["cluster"] != "all") & (cmp["ml_scenario"] == "temporal") & (cmp["tier"] == "T3")]
    clg_best = (clg.sort_values("dKGE_median", ascending=False).groupby("cluster").head(1)
                .sort_values("cluster")[["cluster", "model", "n_sites", "KGE_ml", "KGE_budyko", "dKGE_median",
                                         "share_improved", "wilcoxon_p"]])
    g = gain[gain["model"].isin([best_ung] + ([best_seq] if best_seq else []))]
    g = g[["scenario", "model", "from", "to", "n_sites", "dKGE_median", "share_improved", "wilcoxon_p"]]
    nat = summ[(summ["subset"] == "natural") & (summ["cluster"] == "all") & (summ["tier"].isin(["T3", "Budyko"]))]
    natp = nat.pivot_table(index="model", columns="scenario", values="KGE_median").round(2).reset_index()

    txt = f"""# Phase 3 report — data-driven ETa models across data tiers and hydroclimates (auto-generated)

Target: monthly ET_mds at {len(ft):,} valid tower-months ({ft['Site_ID'].nunique()} towers). Folds identical to Phase 2
(spatial: 10 folds grouped by ISIMIP grid cell; temporal: 3 contiguous year blocks per tower, training rows sharing
the grid cell and year of a test row removed). Hyper-parameters of XGB / LGBM / CatBoost tuned by Optuna inside each
outer training set (nested, inner folds grouped by grid cell); neural networks: fixed architectures, early stopping
on a grouped hold-out, ensemble of {len(p3['nn_seeds'])} seeds. Tower metrics need ≥ 12 months; medians across towers.

Data tiers: T1 = P, T (+ Hargreaves PET); T2 = + shortwave radiation; T3 = all ISIMIP3a variables (+ PM PET, snow,
CO2, climate descriptors, elevation, Phase-1 cluster) — the projection tier; T4 = T3 + IGBP, water-input class,
canopy height, soil texture.

## 1. Median tower KGE of every data-driven model
{md_table(piv)}

Budyko references (Phase 2, same rows):
{md_table(refs)}

## 2. Paired comparison with Greve-monthly-W (median tower ΔKGE, share of towers improved, Wilcoxon p)
Ungauged towers (ML spatial CV vs Greve with *cluster* parameters, its best ungauged configuration):
{md_table(fmt(cm_ung))}

Gauged towers (temporal CV of both):
{md_table(fmt(cm_g))}

## 3. Best data-driven model per cluster (tier T3)
Ungauged:
{md_table(cl_best)}

Gauged:
{md_table(clg_best)}

## 4. Value of data (paired tower ΔKGE between tiers)
{md_table(g)}

## 5. Natural / rainfed towers only (T3 and Budyko)
{md_table(natp)}
"""
    if ngb_f.exists():
        pr = pd.read_csv(ngb_f)
        pr = pr[pr["cluster"].astype(str) == "all"][["scenario", "tier", "n", "coverage50", "coverage90", "CRPS", "MAE",
                                                      "CRPS_skill_vs_MAE"]]
        txt += f"\n## 6. NGBoost probabilistic skill\n{md_table(pr)}\n"
    if shap_f.exists():
        sg = pd.read_csv(shap_f, dtype={"cluster": str})
        sg = sg[sg["tier"] == "T4"].pivot(index="cluster", columns="group", values="share").round(2).reset_index()
        txt += f"\n## 7. LightGBM SHAP attribution by feature group (T4, share of mean |SHAP|)\n{md_table(sg)}\n"
    txt += "\n## 8. Figures\n" + "\n".join(f"![](figures/{f.name})" for f in sorted(figd.glob("F3_*.png"))) + "\n"
    (od / "phase3_report.md").write_text(txt, encoding="utf-8")
    log.info("Report written; best ungauged T3 model: %s; best sequence model: %s", best_ung, best_seq)


if __name__ == "__main__":
    main()
