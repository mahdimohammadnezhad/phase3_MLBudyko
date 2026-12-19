"""Run the Phase 3 pipeline (data-driven ETa models across data tiers and hydroclimates).

Steps
  1  features      feature table + 12-month sequences            (seconds; already done, inputs are shipped)
  2  tabular       Ridge, LGBM, NGBoost, XGB, CatBoost            (CPU; uses all cores)
  3  tabpfn        TabPFN v2                                     (only with --tabpfn; GPU recommended)
  4  deep          MLP, KAN, LSTM, EA-LSTM, TCN, Transformer      (GPU if available, else parallel CPU)
  5  evaluate      skill + comparison with the Budyko models     (minutes)
  6  interpret     SHAP attribution (LightGBM)                    (minutes)
  7  report        figures + outputs/phase3/phase3_report.md      (minutes)

Every model x scenario x tier is checkpointed (data/processed/phase3/parts/); after an interruption simply run the
same command again and finished parts are skipped.

Examples (from the multiclimate_eta folder):
    python run_phase3.py --check                  # environment check only (packages, GPU, input files)
    python run_phase3.py --quick                  # smoke test of steps 2-4 (few minutes), results in parts/../quick
    python run_phase3.py                          # full run, steps 1-7 (TabPFN skipped)
    python run_phase3.py --tabpfn                 # full run including TabPFN
    python run_phase3.py --from 4 --to 4 --models LSTM EA-LSTM    # only some neural models
    python run_phase3.py --from 5                 # evaluation, SHAP and report only
"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

TAB = ["Ridge", "LGBM", "NGBoost", "XGB", "CatBoost"]
NN = ["MLP", "KAN", "LSTM", "EA-LSTM", "TCN", "Transformer"]
INPUTS = ["data/processed/phase2/model_table.parquet", "data/processed/phase2/forcing_monthly.parquet",
          "data/processed/phase2/oof_budyko.parquet", "data/processed/phase1/site_clusters.csv",
          "outputs/phase1/tables/representative_sites.csv"]


def check() -> bool:
    ok = True
    print(f"Python {platform.python_version()} on {platform.platform()}")
    for mod in ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "yaml", "matplotlib", "joblib", "optuna",
                "lightgbm", "xgboost", "catboost", "ngboost", "torch"]:
        try:
            m = importlib.import_module(mod)
            print(f"  [ok] {mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  [MISSING] {mod}: {e}")
    try:
        importlib.import_module("tabpfn")
        print("  [ok] tabpfn (optional)")
    except Exception:  # noqa: BLE001
        print("  [--] tabpfn not installed (optional, only for --tabpfn)")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}  -> neural networks and TabPFN run on the GPU")
        else:
            print("  GPU: none -> neural networks run on CPU (parallel processes)")
    except Exception:  # noqa: BLE001
        pass
    import os
    print(f"  CPU cores: {os.cpu_count()}")
    for f in INPUTS:
        e = (ROOT / f).exists()
        ok &= e
        print(f"  [{'ok' if e else 'MISSING'}] {f}")
    print("Environment OK" if ok else "Environment has problems (see above)")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--to", dest="stop", type=int, default=7)
    ap.add_argument("--tabpfn", action="store_true", help="include step 3 (TabPFN)")
    ap.add_argument("--quick", action="store_true", help="smoke test of steps 2-4 only")
    ap.add_argument("--check", action="store_true", help="check the environment and exit")
    ap.add_argument("--models", nargs="*", help="restrict steps 2/4 to these models")
    ap.add_argument("--tiers", nargs="*")
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda (steps 3-4)")
    ap.add_argument("--jobs", type=int, help="parallel CPU processes for neural networks")
    ap.add_argument("--force", action="store_true", help="recompute finished checkpoints")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    if a.quick:
        a.start, a.stop = max(a.start, 2), min(a.stop, 4)
    common = dict(tiers=a.tiers, scenarios=a.scenarios, quick=a.quick, force=a.force)
    steps = [
        (1, "src.phase3.p3_01_features", "feature table and 12-month sequences", {}),
        (2, "src.phase3.p3_02_tabular", "tabular models",
         dict(models=[m for m in (a.models or TAB) if m in TAB], **common)),
        (3, "src.phase3.p3_03_tabpfn", "TabPFN v2", dict(device=a.device, **common)),
        (4, "src.phase3.p3_04_deep", "neural networks",
         dict(models=[m for m in (a.models or NN) if m in NN], device=a.device, jobs=a.jobs, **common)),
        (5, "src.phase3.p3_05_evaluate", "skill evaluation and comparison with Budyko", {}),
        (6, "src.phase3.p3_06_interpret", "SHAP attribution (LightGBM)", {}),
        (7, "src.phase3.p3_07_figures_report", "figures + report", {}),
    ]
    t_all = time.time()
    for n, mod, desc, kw in steps:
        if n < a.start or n > a.stop or (n == 3 and not a.tabpfn):
            continue
        if kw.get("models") == []:
            continue
        t0 = time.time()
        print(f"\n=== Phase 3 step {n}: {desc} ===", flush=True)
        importlib.import_module(mod).main(**kw)
        print(f"=== step {n} done in {(time.time() - t0) / 60:.1f} min ===", flush=True)
    print(f"\nAll requested steps finished in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
