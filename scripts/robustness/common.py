"""
Shared helpers for the robustness re-analyses (scripts/robustness/).

Every stage script:
  * reads its inputs from paths given on the command line (no hard-coded user folders);
  * writes its outputs to one folder per stage (``--out``), always with a ``resumo.md``
    (summary in Portuguese, for the project log) and a ``run_info.json`` (inputs, parameters,
    package versions, date), so each result can be traced back to the exact run.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGES = ["numpy", "pandas", "scipy", "statsmodels", "pygam", "rasterio", "geopandas",
            "libpysal", "esda", "spreg"]


def load_sample(path: str | Path, ndvi_col: str = "NDVI", pd_col: str = "DP") -> pd.DataFrame:
    """Read a grid sample (one row per 250 m cell) and add the cell centre (x, y).

    Keeps only rows with a valid NDVI (-1 to 1) and PD > 0, as in the papers. The number of
    dropped rows is stored in ``df.attrs['dropped']`` so it can be reported.
    """
    df = pd.read_csv(path)
    df["x"] = (df["left"] + df["right"]) / 2
    df["y"] = (df["top"] + df["bottom"]) / 2
    ok = (df[ndvi_col].notna() & df[pd_col].notna() & (df[pd_col] > 0)
          & df[ndvi_col].between(-1, 1))
    out = df.loc[ok].rename(columns={ndvi_col: "NDVI", pd_col: "DP"}).reset_index(drop=True)
    out.attrs["dropped"] = int((~ok).sum())
    out.attrs["source"] = str(path)
    return out


def versions() -> dict:
    v = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in PACKAGES:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return v


def write_run_info(out: Path, stage: str, inputs: dict, params: dict) -> None:
    info = {
        "stage": stage,
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {k: str(v) for k, v in inputs.items()},
        "params": params,
        "versions": versions(),
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def write_summary(out: Path, title: str, lines: list[str]) -> None:
    """Write resumo.md (Portuguese summary for the project log)."""
    text = f"# {title}\n\n" + "\n".join(lines).rstrip() + "\n"
    (out / "resumo.md").write_text(text, encoding="utf-8")


def fint(n) -> str:
    """Integer with Brazilian thousands separator (dot)."""
    return f"{int(n):,}".replace(",", ".")


def fmt(x: float, nd: int = 3) -> str:
    """Number in Brazilian format (decimal comma) for resumo.md."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/d"
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# PD classes of the papers (inhab/ha): 47 and 95 (tract tertiles of 2022 computed with
# households) and the alternative tertiles with residents (110.8 and 227.0).
PAPER_THRESHOLDS = (47.0, 95.0)
RESIDENT_TERTILES = (110.8, 227.0)


def pd_classes(dp: pd.Series, thresholds=PAPER_THRESHOLDS) -> pd.Series:
    lo, hi = thresholds
    return pd.Series(np.select([dp < lo, dp < hi], ["low", "medium"], "high"), index=dp.index)


def corr_table(df: pd.DataFrame, thresholds=PAPER_THRESHOLDS, label: str = "") -> pd.DataFrame:
    """N, Pearson r, Spearman rho (naive p-values) and OLS slope, overall and per PD class."""
    from scipy.stats import pearsonr, spearmanr
    rows = []
    cls = pd_classes(df["DP"], thresholds)
    groups = [("all", df)] + [(c, df[cls == c]) for c in ("low", "medium", "high")]
    for name, g in groups:
        row = {"set": label, "pd_class": name, "n": len(g)}
        if len(g) > 3:
            r, pr = pearsonr(g["DP"], g["NDVI"])
            rho, ps = spearmanr(g["DP"], g["NDVI"])
            slope = np.polyfit(g["DP"], g["NDVI"], 1)[0]
            row.update(pearson_r=r, pearson_p=pr, spearman_rho=rho, spearman_p=ps,
                       ols_slope_ndvi_per_inhab_ha=slope)
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, floatfmt: str = ".4g") -> str:
    """Small Markdown table without extra dependencies."""
    cols = list(df.columns)
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return format(v, floatfmt) if np.isfinite(v) else "n/d"
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)
