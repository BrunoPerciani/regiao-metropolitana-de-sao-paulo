"""Shared helpers for the Phase A notebooks: paths, cache, run log and formatting."""
from __future__ import annotations

import json
import os
import pickle
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

# Root of the repository (this file is in scripts/robustness/).
REPO = Path(__file__).resolve().parents[2]
# Packages whose versions are written to run_info_*.json, so every result says what produced it.
PACKAGES = ["numpy", "pandas", "scipy", "statsmodels", "pygam", "libpysal", "esda", "spreg", "pyarrow"]


def paths():
    """Input and output folders. Override with the environment variables
    RMSP_PHASE_B (folder with cells_long.parquet, from Release data-v2.0), RMSP_IBGE (folder with
    cells_2022.parquet and municipalities_2022.gpkg, Release data-v2.0), RMSP_STATE (optional:
    municipalities of the state of Sao Paulo, IBGE, for the map background and the sea) and
    RMSP_PHASE_A_OUT. Step 8 (income) also reads RMSP_INCOME (IBGE table of income by census tract,
    Census 2022, "Rendimento do Responsavel"; default: the SPMR extract in data/census/income/) and RMSP_TRACTS (census tracts 2022 of the state, IBGE)."""
    # Defaults point inside the repository; the large inputs (Release files) can live anywhere and be
    # pointed to with the environment variables.
    phase_b = Path(os.environ.get("RMSP_PHASE_B", REPO / "data" / "phase_b"))
    out = Path(os.environ.get("RMSP_PHASE_A_OUT", REPO / "results" / "reanalysis" / "phase_a"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    ibge = Path(os.environ.get("RMSP_IBGE", REPO / "data" / "ibge"))
    return {"cells": phase_b / "cells_long.parquet",
            "cells_geom_2022": ibge / "cells_2022.parquet",
            "municipalities": ibge / "municipalities_2022.gpkg",
            "phase_c": Path(os.environ.get("RMSP_PHASE_C", REPO / "results" / "reanalysis" / "phase_c")),
            "state": Path(os.environ["RMSP_STATE"]) if os.environ.get("RMSP_STATE") else None,
            "cells_2010": REPO / "data" / "census" / "grid" / "cells_2010.csv",
            # SPMR extract in the repository; the national IBGE table also works (RMSP_INCOME).
            "income": Path(os.environ.get("RMSP_INCOME", REPO / "data" / "census" / "income" /
                                          "income_householder_tracts_2022_spmr.csv")),
            "favelas": Path(os.environ.get("RMSP_FAVELAS", REPO / "data" / "census" / "favelas" /
                                           "favelas_comunidades_urbanas_2022_spmr.gpkg")),
            "tracts": Path(os.environ.get("RMSP_TRACTS", REPO / "data" / "census" / "income" / "SP_setores_CD2022.zip")),
            "out": out, "cache": out / "cache"}


def cached(path: Path, fn, *args, refresh=False, **kwargs):
    """Run fn once and keep its result in `path` (pickle); delete the file to recompute."""
    path = Path(path)
    if path.exists() and not refresh:
        with open(path, "rb") as f:
            return pickle.load(f)
    res = fn(*args, **kwargs)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return res


def versions() -> dict:
    """Python, operating system and package versions of the current run."""
    v = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in PACKAGES:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return v


def write_run_info(out: Path, stage: str, params: dict) -> None:
    """Write run_info_<stage>.json: when the stage ran, with which parameters and package versions."""
    info = {"stage": stage, "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "params": params, "versions": versions()}
    (Path(out) / f"run_info_{stage}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str),
                                                      encoding="utf-8")


def fint(n) -> str:
    """Integer with "." as thousands separator (Brazilian style), for text and tables."""
    return f"{int(n):,}".replace(",", ".")


def fmt(x, nd: int = 3) -> str:
    """Number with nd decimals, "," as decimal mark and "." for thousands; "n/d" when missing."""
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "n/d"
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fp(p) -> str:
    """p-value for text: < 0,001 below that."""
    if p is None or not np.isfinite(p):
        return "n/d"
    return "< 0,001" if p < 0.001 else fmt(p, 3)


def md_table(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    """Markdown table of a DataFrame (used in the summaries); missing numbers appear as "n/d"."""
    cols = list(df.columns)

    def cell(v):
        if isinstance(v, (float, np.floating)):
            return format(v, floatfmt) if np.isfinite(v) else "n/d"
        return str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)
