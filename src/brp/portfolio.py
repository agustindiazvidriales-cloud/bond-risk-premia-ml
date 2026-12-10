"""Economic value of bond return forecasts.

A mean-variance investor (gamma = 5) splits wealth between an n-year zero and
the one-year zero (risk-free over the one-year horizon). At every month-end t
a new one-year "cohort" is opened with weight

    w_t = clip( E_t[xr^(n)] / (gamma * sigma2_t), -1, 2 ),

and held for twelve months, so twelve overlapping cohorts are alive at any
time (Jegadeesh-Titman). sigma2_t is an exponentially weighted variance of
realised one-year excess returns (Thornton & Valente, 2012, alpha = 0.05),
computed only from returns realised by t and common to all models, so
differences across models come from the forecasts alone.

Monthly cohort returns use the full yield curve (bond with maturity
12n - j months after j months), hence the strategy has a proper monthly return
series for Sharpe ratios, drawdowns, turnover and transaction costs. Trading
costs are charged on gross notional: each month the expiring cohort's bond is
sold and the new cohort's bond is bought.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import config as C
from .evaluation import nw_se_mean


def ewma_variance(xr: pd.Series, origins: pd.PeriodIndex) -> pd.Series:
    """Ex-ante variance from returns realised by each origin (s <= t - 12)."""
    x = xr.dropna()
    out = {}
    for t in origins:
        past = x[x.index <= t - C.HORIZON]
        dev2 = (past - past.mean()) ** 2
        lags = np.arange(len(dev2))[::-1]
        w = C.EWMA_ALPHA * np.exp(-C.EWMA_ALPHA * lags)
        out[t] = float(np.sum(w * dev2.to_numpy()) / w.sum())
    return pd.Series(out)


def cohort_excess_returns(lp: pd.DataFrame, n: int, origins: pd.PeriodIndex) -> pd.DataFrame:
    """R[t, j] = month-j log return of the n-year zero bought at t minus that of the 1-year zero."""
    out = np.full((len(origins), 12), np.nan)
    for i, t in enumerate(origins):
        for j in range(1, 13):
            a, b = t + j - 1, t + j
            if b not in lp.index:
                continue
            rn = lp.at[b, 12 * n - j] - lp.at[a, 12 * n - j + 1]
            r1 = lp.at[b, 12 - j] - lp.at[a, 12 - j + 1]
            out[i, j - 1] = rn - r1
    return pd.DataFrame(out, index=origins, columns=range(1, 13))


def strategy(weights: pd.Series, R: pd.DataFrame) -> pd.DataFrame:
    """Monthly excess return and gross notional traded of the overlapping-cohort strategy."""
    origins = weights.index
    months = pd.period_range(origins[0] + 12, origins[-1] + 1, freq="M")
    rows = []
    for m in months:
        ks = range(1, 13)
        r = np.mean([weights.get(m - k, np.nan) * R.at[m - k, k] if (m - k) in R.index else np.nan for k in ks])
        traded = (abs(weights.get(m - 1, 0.0)) + abs(weights.get(m - 13, 0.0))) / 12.0
        rows.append((m, r, traded))
    return pd.DataFrame(rows, columns=["month", "ret", "traded"]).set_index("month").dropna()


def metrics(s: pd.DataFrame, cost_bps: float = 0.0) -> dict:
    r = s["ret"] - cost_bps / 1e4 * s["traded"]
    mu, sd = 12 * r.mean(), np.sqrt(12) * r.std(ddof=1)
    wealth = np.exp(r.cumsum())
    mdd = float((1 - wealth / wealth.cummax()).max())
    cer = mu - 0.5 * C.GAMMA * 12 * r.var(ddof=1)
    return {"mean": mu, "vol": sd, "sharpe": mu / sd if sd > 0 else np.nan, "mdd": mdd, "cer": cer,
            "turnover": 12 * s["traded"].mean()}


def utility_series(s: pd.DataFrame, cost_bps: float = 0.0) -> pd.Series:
    r = s["ret"] - cost_bps / 1e4 * s["traded"]
    return 12 * r - 0.5 * C.GAMMA * 12 * (r - r.mean()) ** 2


def evaluate(res: dict, lp: pd.DataFrame, models, n: int, start=None, end=None) -> pd.DataFrame:
    """Economic evaluation of the n-year bond strategy for a list of models (benchmark: HM)."""
    fc = res["forecasts"]
    origins = res["realised"].index
    col = f"xr{n}"
    sigma2 = ewma_variance(res["xr_full"][col], origins)
    R = cohort_excess_returns(lp, n, origins)
    strat = {}
    for m in ["HM"] + [m for m in models if m != "HM"] + ["Buy & hold"]:
        if m == "Buy & hold":
            w = pd.Series(1.0, index=origins)
        else:
            w = (fc[m][col] / (C.GAMMA * sigma2)).clip(C.W_MIN, C.W_MAX)
        s = strategy(w, R)
        if start:
            s = s[s.index >= pd.Period(start, freq="M")]
        if end:
            s = s[s.index <= pd.Period(end, freq="M")]
        strat[m] = s
    rows = []
    base = strat["HM"]
    for m, s in strat.items():
        out = {"model": m, **metrics(s)}
        for c in C.TC_BPS:
            out[f"cer_gain_{c}"] = 1e4 * (metrics(s, c)["cer"] - metrics(base, c)["cer"])
        d = (utility_series(s) - utility_series(base)).dropna()
        out["p_cer"] = np.nan if m == "HM" or d.std() == 0 else float(
            1 - __import__("scipy.stats").stats.norm.cdf(d.mean() / nw_se_mean(d.to_numpy(), C.HORIZON)))

        def gain(c, s=s):
            return metrics(s, c)["cer"] - metrics(base, c)["cer"]

        if m in ("HM",):
            out["breakeven_bps"] = np.nan
        elif gain(0) <= 0:
            out["breakeven_bps"] = 0.0
        elif gain(500) > 0:
            out["breakeven_bps"] = np.inf
        else:
            out["breakeven_bps"] = brentq(gain, 0, 500)
        rows.append(out)
    table = pd.DataFrame(rows).set_index("model")
    return table, strat
