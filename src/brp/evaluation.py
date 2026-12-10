"""Statistical evaluation of out-of-sample forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config as C

MAT_COLS = [f"xr{n}" for n in C.MATURITIES]


def nw_se_mean(x: np.ndarray, lags: int = C.HORIZON) -> float:
    """Newey-West standard error of the sample mean (Bartlett kernel)."""
    x = np.asarray(x, float)
    x = x - x.mean()
    T = len(x)
    s = x @ x / T
    for L in range(1, min(lags, T - 1) + 1):
        s += 2 * (1 - L / (lags + 1)) * (x[L:] @ x[:-L]) / T
    return float(np.sqrt(max(s, 1e-30) / T))


def r2_oos(y, f, b) -> float:
    m = np.isfinite(y) & np.isfinite(f) & np.isfinite(b)
    return float(1 - np.sum((y[m] - f[m]) ** 2) / np.sum((y[m] - b[m]) ** 2))


def clark_west(y, f, b, lags: int = C.HORIZON) -> float:
    """One-sided p-value of the Clark-West (2007) MSPE-adjusted test (H0: R2_oos <= 0)."""
    m = np.isfinite(y) & np.isfinite(f) & np.isfinite(b)
    y, f, b = y[m], f[m], b[m]
    d = (y - b) ** 2 - ((y - f) ** 2 - (b - f) ** 2)
    t = d.mean() / nw_se_mean(d, lags)
    return float(1 - norm.cdf(t))


def _ew(df: pd.DataFrame) -> pd.Series:
    return df[MAT_COLS].mean(axis=1)


def r2_table(res: dict, start=None, end=None, models=None, mask: pd.Series | None = None) -> pd.DataFrame:
    """R2_oos (%) and Clark-West p-values for each maturity and the EW portfolio."""
    fc, y = res["forecasts"], res["realised"]
    idx = y.index
    sel = np.ones(len(idx), bool)
    if start:
        sel &= idx >= pd.Period(start, freq="M")
    if end:
        sel &= idx <= pd.Period(end, freq="M")
    if mask is not None:
        sel &= mask.reindex(idx).fillna(False).to_numpy().astype(bool)
    sel &= y[MAT_COLS].notna().all(axis=1).to_numpy()
    hm = fc["HM"]
    rows = []
    for m in models or [k for k in fc if k != "HM"]:
        if m not in fc:
            continue
        f = fc[m]
        row = {"model": m}
        for c in MAT_COLS + ["EW"]:
            yy = (_ew(y) if c == "EW" else y[c]).to_numpy()[sel]
            ff = (_ew(f) if c == "EW" else f[c]).reindex(idx).to_numpy()[sel]
            bb = (_ew(hm) if c == "EW" else hm[c]).reindex(idx).to_numpy()[sel]
            row[f"R2_{c}"] = 100 * r2_oos(yy, ff, bb)
            row[f"p_{c}"] = clark_west(yy, ff, bb)
        row["n"] = int(sel.sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def cum_sse_diff(res: dict, model: str, col: str = "xr10") -> pd.Series:
    """Cumulative SSE(HM) - SSE(model); rising = model beats the historical mean."""
    y, f, b = res["realised"][col], res["forecasts"][model][col], res["forecasts"]["HM"][col]
    d = ((y - b) ** 2 - (y - f) ** 2).dropna()
    return d.cumsum()


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
