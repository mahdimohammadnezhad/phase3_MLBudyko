"""Configuration loader and common helpers (paths, logging)."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: Path | str = CONFIG_FILE) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve(p: str | None) -> Path | None:
    """Resolve a config path: absolute paths are kept, relative ones are anchored at PROJECT_ROOT."""
    if p is None:
        return None
    pp = Path(p)
    return pp if pp.is_absolute() else PROJECT_ROOT / pp


def ensure_dirs(cfg: dict) -> None:
    for key in ("external_dir", "interim_dir", "processed_dir", "out_dir"):
        resolve(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    for sub in ("figures", "tables", "logs"):
        (resolve(cfg["paths"]["out_dir"]) / sub).mkdir(parents=True, exist_ok=True)


def phase_out_dir(name: str, cfg: dict) -> Path:
    """Output folder of the phase a script belongs to (script names start with p<N>_)."""
    if name.startswith("p") and name[1].isdigit() and name[1] != "0":
        key = f"phase{name[1]}"
        if key in cfg and "out_dir" in cfg[key]:
            return resolve(cfg[key]["out_dir"])
    return resolve(cfg["paths"]["out_dir"])


def get_logger(name: str, cfg: dict) -> logging.Logger:
    ensure_dirs(cfg)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    log_dir = phase_out_dir(name, cfg) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_dir / f"{name}.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger
