"""Goodness-of-fit metrics (obs first, sim second). NaN pairs are dropped."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    ok = np.isfinite(o) & np.isfinite(s)
    return o[ok], s[ok]


def kge(o, s):
    """Kling-Gupta efficiency (Gupta et al., 2009)."""
    o, s = _clean(o, s)
    if len(o) < 3 or o.std() == 0 or o.mean() == 0:
        return np.nan
    r = np.corrcoef(o, s)[0, 1] if s.std() > 0 else 0.0
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def nse(o, s):
    o, s = _clean(o, s)
    if len(o) < 3 or o.var() == 0:
        return np.nan
    return 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def rmse(o, s):
    o, s = _clean(o, s)
    return float(np.sqrt(((o - s) ** 2).mean())) if len(o) else np.nan


def nrmse(o, s):
    """RMSE normalised by the observed mean (as in Mohammadnezhad et al., 2025)."""
    o, s = _clean(o, s)
    return rmse(o, s) / o.mean() if len(o) and o.mean() != 0 else np.nan


def pbias(o, s):
    o, s = _clean(o, s)
    return float(100 * (s.sum() - o.sum()) / o.sum()) if len(o) and o.sum() != 0 else np.nan


def r2(o, s):
    o, s = _clean(o, s)
    if len(o) < 3 or o.std() == 0 or s.std() == 0:
        return np.nan
    return float(np.corrcoef(o, s)[0, 1] ** 2)


ALL = {"KGE": kge, "NSE": nse, "RMSE": rmse, "NRMSE": nrmse, "PBIAS": pbias, "R2": r2}


def score(o, s) -> dict:
    o2, _ = _clean(o, s)
    return {"n": len(o2), **{k: f(o, s) for k, f in ALL.items()}}


def score_frame(df: pd.DataFrame, obs: str, sim: str, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **score(g[obs].values, g[sim].values)})
    return pd.DataFrame(rows)
