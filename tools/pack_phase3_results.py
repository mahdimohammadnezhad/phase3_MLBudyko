"""Zip the Phase 3 results so they can be copied back to the main project.

Usage (from the multiclimate_eta folder):  python tools/pack_phase3_results.py
Creates phase3_results_<computer>_<date>.zip containing
  data/processed/phase3/   (oof_*.parquet, parts/ checkpoints, shap_T4.parquet)
  outputs/phase3/          (tables, figures, logs, report)
Unzip it into the main multiclimate_eta folder (same relative paths).
"""
from __future__ import annotations

import datetime as dt
import platform
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [ROOT / "data/processed/phase3", ROOT / "outputs/phase3"]
SKIP_NAMES = {"features.parquet", "sequences.npz"}        # inputs, already in the main project

name = f"phase3_results_{platform.node()}_{dt.datetime.now():%Y%m%d_%H%M}.zip"
n = 0
with zipfile.ZipFile(ROOT / name, "w", zipfile.ZIP_DEFLATED) as z:
    for base in INCLUDE:
        for f in sorted(base.rglob("*")):
            if f.is_file() and f.name not in SKIP_NAMES and "quick" not in f.parts:
                z.write(f, f.relative_to(ROOT).as_posix())
                n += 1
print(f"{n} files -> {ROOT / name}")
