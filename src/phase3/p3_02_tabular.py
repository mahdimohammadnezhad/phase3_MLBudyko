"""Phase 3 - Step 2: tabular data-driven models, out-of-fold (OOF) predictions for every scenario x data tier.

Models
  Ridge     standardised linear baseline (RidgeCV, median imputation)
  XGB       XGBoost (hist)          } hyper-parameters tuned by Optuna (TPE) with *nested* CV: inside every outer
  LGBM      LightGBM                } training set, `optuna_trials` trials scored by RMSE on `inner_folds` folds
  CatBoost  CatBoost                } grouped by grid cell; number of trees by early stopping on the inner folds
  NGBoost   NGBoost (Normal) - probabilistic; fixed hyper-parameters, early stopping on a grouped hold-out;
            also stores the predictive standard deviation (ET_sd)
No information of the outer test rows is used for tuning, early stopping or imputation.

Usage: python src/phase3/p3_02_tabular.py [--models LGBM XGB ...] [--tiers T1 ...] [--scenarios temporal ...]
                                          [--quick] [--force] [--threads N]
Output: data/processed/phase3/oof_<model>.parquet  (Site_ID, year, month, scenario, tier, split, model, ET_pred[, ET_sd])
        outputs/phase3/tables/hparams_<model>.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import get_logger, load_config, resolve  # noqa: E402
from src.utils.ml import (design_matrix, inner_holdout, inner_splits, merge_parts, outer_splits,  # noqa: E402
                          part_files, run_settings)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
N_THREADS = 4
MAX_TREES = 1000
ES = 50


# ------------------------------------------------------------------ boosted-tree wrappers
def _fit_gbm(name, params, Xtr, ytr, Xva=None, yva=None, n_trees=None, seed=0):
    """Fit one GBM. With a validation set: early stopping, returns (model, best_iteration)."""
    if name == "LGBM":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=n_trees or MAX_TREES, random_state=seed, n_jobs=N_THREADS, verbose=-1,
                              bagging_freq=1, **params)
        if Xva is not None:
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(ES, verbose=False)])
            return m, m.best_iteration_
        m.fit(Xtr, ytr)
        return m, n_trees
    if name == "XGB":
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=n_trees or MAX_TREES, random_state=seed, n_jobs=N_THREADS,
                             tree_method="hist", early_stopping_rounds=ES if Xva is not None else None, **params)
        if Xva is not None:
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            return m, m.best_iteration + 1
        m.fit(Xtr, ytr, verbose=False)
        return m, n_trees
    if name == "CatBoost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=n_trees or MAX_TREES, random_seed=seed, thread_count=N_THREADS, verbose=0,
                              allow_writing_files=False, **params)
        if Xva is not None:
            m.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=ES)
            return m, m.get_best_iteration() + 1
        m.fit(Xtr, ytr)
        return m, n_trees
    raise ValueError(name)


def _space(name, tr: optuna.Trial) -> dict:
    lr = tr.suggest_float("learning_rate", 0.05, 0.2, log=True)
    if name == "LGBM":
        return {"learning_rate": lr, "num_leaves": tr.suggest_int("num_leaves", 8, 128, log=True),
                "min_child_samples": tr.suggest_int("min_child_samples", 10, 200, log=True),
                "colsample_bytree": tr.suggest_float("colsample_bytree", 0.4, 1.0),
                "subsample": tr.suggest_float("subsample", 0.5, 1.0),
                "reg_lambda": tr.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "XGB":
        return {"learning_rate": lr, "max_depth": tr.suggest_int("max_depth", 3, 10),
                "min_child_weight": tr.suggest_float("min_child_weight", 1, 50, log=True),
                "colsample_bytree": tr.suggest_float("colsample_bytree", 0.4, 1.0),
                "subsample": tr.suggest_float("subsample", 0.5, 1.0),
                "reg_lambda": tr.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "CatBoost":
        return {"learning_rate": lr, "depth": tr.suggest_int("depth", 4, 9),
                "l2_leaf_reg": tr.suggest_float("l2_leaf_reg", 1, 20, log=True),
                "rsm": tr.suggest_float("rsm", 0.4, 1.0)}
    raise ValueError(name)


def tuned_gbm(name, Xtr, ytr, inner, n_trials, seed):
    """Nested tuning on inner folds; refit on the full outer training set with the mean early-stopped size."""
    def objective(trial):
        p = _space(name, trial)
        rmses, iters = [], []
        for a, b in inner:
            m, it = _fit_gbm(name, p, Xtr.iloc[a], ytr[a], Xtr.iloc[b], ytr[b], seed=seed)
            rmses.append(np.sqrt(np.mean((m.predict(Xtr.iloc[b]) - ytr[b]) ** 2)))
            iters.append(it)
        trial.set_user_attr("n_trees", int(np.mean(iters)))
        return float(np.mean(rmses))

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(objective, n_trials=n_trials)
    best = st.best_trial
    n_trees = max(20, int(best.user_attrs["n_trees"] * 1.1))  # refit on all training rows, ~10 % more trees
    model, _ = _fit_gbm(name, best.params, Xtr, ytr, n_trees=n_trees, seed=seed)
    return model, {**best.params, "n_trees": n_trees, "inner_rmse": best.value}


# ------------------------------------------------------------------ other tabular models
def ridge(Xtr, ytr, Xte):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    m.fit(Xtr, ytr)
    return m.predict(Xte), {"alpha": float(m[-1].alpha_)}


def ngboost(Xtr, ytr, Xte, mtr, seed):
    from ngboost import NGBRegressor
    from ngboost.distns import Normal
    from sklearn.tree import DecisionTreeRegressor
    med = Xtr.median()
    Xtr, Xte = Xtr.fillna(med).to_numpy(), Xte.fillna(med).to_numpy()
    a, b = inner_holdout(mtr, 0.15, seed)
    base = DecisionTreeRegressor(criterion="friedman_mse", max_depth=4, min_samples_leaf=20, random_state=seed)
    # CPU budget: the early-stopped model (trained on 85 % of the training cells) is used directly, no refit
    m = NGBRegressor(Dist=Normal, Base=base, n_estimators=1000, learning_rate=0.05, minibatch_frac=0.5,
                     random_state=seed, verbose=False)
    m.fit(Xtr[a], ytr[a], X_val=Xtr[b], Y_val=ytr[b], early_stopping_rounds=ES)
    n_best = (m.best_val_loss_itr or 1000) + 1
    d = m.pred_dist(Xte, max_iter=n_best)
    return d.loc, d.scale, {"n_estimators": n_best}


# ------------------------------------------------------------------ driver
def run_unit(name, ft, X, y, sc, tier, st, seed, log):
    """All outer splits of one (model, scenario, tier); returns OOF rows and per-split info."""
    rows, hp = [], []
    for k, (sid, tr, te) in enumerate(outer_splits(ft, sc)):
        if st["max_splits"] is not None and k >= st["max_splits"]:
            break
        t0 = time.time()
        Xtr, Xte, ytr = X.iloc[tr].reset_index(drop=True), X.iloc[te], y[tr]
        sd = None
        if name == "Ridge":
            pred, info = ridge(Xtr, ytr, Xte)
        elif name == "NGBoost":
            pred, sd, info = ngboost(Xtr, ytr, Xte, ft.iloc[tr].reset_index(drop=True), seed)
        else:
            inner = inner_splits(ft.iloc[tr].reset_index(drop=True), st["inner_folds"], seed)
            model, info = tuned_gbm(name, Xtr, ytr, inner, st["optuna_trials"], seed)
            pred = model.predict(Xte)
        out = ft.iloc[te][["Site_ID", "year", "month"]].assign(
            scenario=sc, tier=tier, split=sid, model=name, ET_pred=np.asarray(pred, "float32"))
        if sd is not None:
            out["ET_sd"] = np.asarray(sd, "float32")
        rows.append(out)
        hp.append({"model": name, "scenario": sc, "tier": tier, "split": sid, "n_train": len(tr),
                   "n_test": len(te), "n_features": X.shape[1], "seconds": round(time.time() - t0, 1), **info})
        log.info("%s %s %s %s: n_train=%d n_test=%d rmse=%.2f (%.0f s)", name, sc, tier, sid, len(tr),
                 len(te), np.sqrt(np.mean((pred - y[te]) ** 2)), time.time() - t0)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(hp)


def main(models=None, tiers=None, scenarios=None, quick=False, force=False, threads=None) -> None:
    """Each (model, scenario, tier) is saved to data/processed/phase3/parts/ as soon as it is finished; a rerun
    skips finished units (resume after an interruption) unless force=True."""
    global N_THREADS
    N_THREADS = threads or os.cpu_count() or 4
    cfg = load_config()
    p3 = cfg["phase3"]
    st = run_settings(p3, quick)
    log = get_logger("p3_02_tabular", cfg)
    d3, tabs = resolve(p3["data_dir"]), resolve(p3["out_dir"]) / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    ft = pd.read_parquet(d3 / "features.parquet")
    cats = {c: sorted(ft[c].astype(str).unique()) for c in ["cluster", "IGBP", "water_input"]}
    y = ft["ET"].to_numpy(float)
    models = models or ["Ridge", "LGBM", "XGB", "CatBoost", "NGBoost"]
    tiers = tiers or st["tiers"]
    scenarios = scenarios or st["scenarios"]
    log.info("Tabular models %s | tiers %s | scenarios %s | threads %d | quick=%s", models, tiers, scenarios,
             N_THREADS, quick)
    for name in models:
        t0 = time.time()
        for sc in scenarios:
            for tier in tiers:
                f_oof, f_info = part_files(d3, name, sc, tier, quick)
                if f_oof.exists() and not force:
                    log.info("skip %s %s %s (checkpoint exists)", name, sc, tier)
                    continue
                X = design_matrix(ft, tier, one_hot=True, categories=cats)
                oof, hp = run_unit(name, ft, X, y, sc, tier, st, cfg["random_seed"], log)
                oof.to_parquet(f_oof, index=False)
                hp.to_csv(f_info, index=False)
        n = merge_parts(d3, tabs, name, "hparams", quick)
        log.info("== %s finished in %.1f min (%d scenario x tier units merged)", name, (time.time() - t0) / 60, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--tiers", nargs="*")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--quick", action="store_true", help="smoke test (minutes), results in parts/../quick")
    ap.add_argument("--force", action="store_true", help="recompute even if a checkpoint exists")
    ap.add_argument("--threads", type=int)
    a = ap.parse_args()
    main(a.models, a.tiers, a.scenarios, a.quick, a.force, a.threads)
