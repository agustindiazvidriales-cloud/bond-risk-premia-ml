"""Data acquisition and construction.

Raw sources (all public):
  * Liu & Wu (2021) monthly zero-coupon Treasury yields, 1-360 months.
  * Deutsche Bundesbank Svensson parameters for listed Federal securities.
  * FRED-MD (McCracken & Ng, 2016): latest vintage and every historical vintage.
  * NBER recession indicator (FRED series USREC).

`build_processed()` turns the raw files into the compact snapshot stored in
data/processed, which is what the rest of the pipeline reads. The snapshot is
committed to the repository so that every result can be reproduced even if a
source later revises or moves its files.
"""
from __future__ import annotations

import glob
import re
import urllib.request

import numpy as np
import pandas as pd

from . import config as C

# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------
FREDMD = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md"
URLS = {
    "liu_wu/LW_monthly.xlsx": "https://docs.google.com/spreadsheets/d/1-wmStGZHLx55dSYi3gQK2vb3F8dMw_Nb/export?format=xlsx",
    "fredmd/hist_1999_2014.zip": f"{FREDMD}/historical_fred-md.zip",
    "fredmd/hist_2015_2025.zip": f"{FREDMD}/historical-vintages-of-fred-md-2015-01-to-2025-12.zip",
    "fredmd/appendix.zip": f"{FREDMD}/fred-md_appendix0324.zip",
    "bundesbank/svensson_params_monthly.csv": "https://api.statistiken.bundesbank.de/rest/data/BBSIS/"
    "M.I.ZST..EUR.S1311.B.A604._Z.R.A.A._Z._Z.A?format=csv&lang=en",
    "fred/USREC.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC",
}
for _m in ["01", "02", "03", "04", "05", "06", "07", "09", "10"]:
    URLS[f"fredmd/2026-{_m}.csv"] = f"{FREDMD}/monthly/2026-{_m}-md.csv"
URLS["fredmd/2026-08.csv"] = f"{FREDMD}/monthly/2026-rev-08-md.csv"


def download_raw(overwrite: bool = False) -> None:
    """Download every raw file and unpack the FRED-MD archives."""
    import zipfile

    for rel, url in URLS.items():
        dest = C.RAW / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and not overwrite:
            continue
        print(f"downloading {rel}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
            f.write(r.read())
    fm = C.RAW / "fredmd"
    for z, sub in [("hist_1999_2014.zip", "v1999"), ("hist_2015_2025.zip", "v2015"), ("appendix.zip", "appx")]:
        if not (fm / sub).exists():
            zipfile.ZipFile(fm / z).extractall(fm / sub)


# ----------------------------------------------------------------------------
# Yield curves
# ----------------------------------------------------------------------------
def load_us_yields() -> pd.DataFrame:
    """Liu-Wu zero-coupon yields, decimal, continuously compounded; columns = months."""
    raw = pd.read_excel(C.RAW / "liu_wu" / "LW_monthly.xlsx", header=None)
    first = raw.index[raw[0].astype(str).str.fullmatch(r"\d{6}")][0]
    d = raw.iloc[first:].copy()
    idx = pd.PeriodIndex([f"{str(int(v))[:4]}-{str(int(v))[4:]}" for v in d[0]], freq="M")
    y = d.iloc[:, 1:].astype(float).set_axis(idx) / 100.0
    y.columns = range(1, y.shape[1] + 1)
    return y


def load_de_params() -> pd.DataFrame:
    p = pd.read_csv(C.RAW / "bundesbank" / "svensson_params_monthly.csv", skiprows=8, header=None, na_values=["."])
    p = p[[0, 1, 3, 5, 7, 9, 11]]
    p.columns = ["date", "b0", "b1", "b2", "b3", "t1", "t2"]
    p.index = pd.PeriodIndex(p.pop("date"), freq="M")
    return p.astype(float)


def svensson(m_years: np.ndarray, b0, b1, b2, b3, t1, t2) -> np.ndarray:
    """Svensson (1994) spot rate in percent; m in years (m=0 handled as the limit)."""
    m = np.maximum(np.asarray(m_years, dtype=float), 1e-6)
    a, b = m / t1, m / t2
    l1 = (1 - np.exp(-a)) / a
    l2 = l1 - np.exp(-a)
    l3 = (1 - np.exp(-b)) / b - np.exp(-b)
    return b0 + b1 * l1 + b2 * l2 + b3 * l3


def de_yields(max_months: int = 120) -> pd.DataFrame:
    p = load_de_params()
    months = np.arange(1, max_months + 1)
    out = np.vstack([svensson(months / 12, *row) for row in p.to_numpy()]) / 100.0
    return pd.DataFrame(out, index=p.index, columns=months)


def log_prices(y: pd.DataFrame, max_months: int = 120) -> pd.DataFrame:
    """p(m) = -(m/12) y(m); column 0 is the maturity date (p = 0)."""
    cols = list(range(1, max_months + 1))
    p = -y[cols].mul(np.array(cols) / 12.0, axis=1)
    p.insert(0, 0, 0.0)
    return p


def term_structure(lp: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Forward rates (predictors) and 1-year excess log returns (targets).

    f(n)_t = p(n-1)_t - p(n)_t, with f(1) = y(1);
    xr(n)_{t->t+12} = p(n-1)_{t+12} - p(n)_t - y(1)_t, stored at origin t.
    """
    p_year = {n: lp[12 * n] for n in range(0, 11)}
    fwd = pd.DataFrame({f"f{n}": p_year[n - 1] - p_year[n] for n in C.FWD_MATURITIES})
    y1 = -p_year[1]
    xr = pd.DataFrame(
        {f"xr{n}": p_year[n - 1].shift(-C.HORIZON) - p_year[n] - y1 for n in C.MATURITIES}
    )
    return {"fwd": fwd, "xr": xr, "y1": y1}


# ----------------------------------------------------------------------------
# FRED-MD
# ----------------------------------------------------------------------------
def _read_fredmd(path) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(path)
    raw = raw.rename(columns={raw.columns[0]: "sasdate"})
    is_t = raw["sasdate"].astype(str).str.lower().str.startswith("transform")
    tcode = raw.loc[is_t].iloc[0, 1:].astype(float)
    d = raw.loc[~is_t].dropna(subset=["sasdate"])
    dates = pd.to_datetime(d["sasdate"], format="mixed", errors="coerce")
    d = d.loc[dates.notna()]
    idx = pd.PeriodIndex(dates[dates.notna()], freq="M")
    x = d.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").set_axis(idx)
    x = x.loc[:, ~x.columns.duplicated()]
    tcode = tcode[~tcode.index.duplicated()]
    return x, tcode


def transform(x: pd.DataFrame, tcode: pd.Series) -> pd.DataFrame:
    """McCracken-Ng stationarity transformations."""
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for c in x.columns:
            s = x[c]
            t = int(tcode.get(c, 1)) if pd.notna(tcode.get(c, np.nan)) else 1
            ls = np.log(s.where(s > 0))
            out[c] = {
                1: s, 2: s.diff(), 3: s.diff().diff(), 4: ls, 5: ls.diff(), 6: ls.diff().diff(),
                7: (s / s.shift(1) - 1).diff(),
            }[t]
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)


def vintage_files() -> dict[pd.Period, str]:
    fm = C.RAW / "fredmd"
    files = glob.glob(str(fm / "v1999" / "*" / "*.csv")) + glob.glob(str(fm / "v2015" / "*.csv")) + glob.glob(
        str(fm / "2026-*.csv")
    )
    out = {}
    for f in files:
        name = f.split("/")[-1]
        m = re.search(r"(\d{4})[-m](\d{2})", name)
        if m:
            out[pd.Period(f"{m.group(1)}-{m.group(2)}", freq="M")] = f
    return dict(sorted(out.items()))


def macro_groups(columns) -> pd.Series:
    ap = pd.read_csv(C.RAW / "fredmd" / "appx" / "FRED-MD Appendix" / "FRED-MD_updated_appendix.csv", encoding="latin1")
    g = dict(zip(ap["fred"], ap["group"]))
    g.update(C.EXTRA_GROUPS)
    return pd.Series({c: int(g.get(c, 0)) for c in columns}, name="group")


def macro_final() -> pd.DataFrame:
    """Final (revised) FRED-MD panel, transformed; row s = macro data for month s."""
    path = vintage_files()[pd.Period(C.FINAL_VINTAGE, freq="M")]
    x, t = _read_fredmd(path)
    return transform(x, t)


def macro_realtime() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Real-time FRED-MD information sets.

    Returns
      last_rows : index = vintage v (= forecast origin), the latest observation
                  (month v-1) available in vintage v, ragged edge filled with up
                  to three months of carry-forward.
      panels    : long table of the full transformed history of every January
                  vintage, used for re-estimation (column 'vintage').
    """
    files = vintage_files()
    last, panels = {}, []
    for v, f in files.items():
        x, t = _read_fredmd(f)
        z = transform(x, t)
        z = z.loc[z.index <= v - 1].ffill(limit=3)
        last[v] = z.iloc[-1]
        if v.month == 1 and v.year >= int(C.RT_START[:4]):
            zz = z.copy()
            zz.insert(0, "vintage", str(v))
            panels.append(zz)
    last_rows = pd.DataFrame(last).T
    last_rows.index = pd.PeriodIndex(last_rows.index, freq="M")
    return last_rows, pd.concat(panels)


def recession() -> pd.Series:
    r = pd.read_csv(C.RAW / "fred" / "USREC.csv")
    r.index = pd.PeriodIndex(pd.to_datetime(r.iloc[:, 0]), freq="M")
    return r.iloc[:, 1].astype(int).rename("USREC")


# ----------------------------------------------------------------------------
# Processed snapshot
# ----------------------------------------------------------------------------
def _save(df: pd.DataFrame, name: str) -> None:
    out = df.copy()
    out.index = out.index.astype(str)
    out.to_csv(C.PROCESSED / f"{name}.csv.gz", index_label="date")


def _load(name: str) -> pd.DataFrame:
    df = pd.read_csv(C.PROCESSED / f"{name}.csv.gz", index_col=0)
    df.index = pd.PeriodIndex(df.index, freq="M")
    return df


def build_processed() -> None:
    us = log_prices(load_us_yields()).loc[C.US_START:]
    de = log_prices(de_yields()).loc[C.DE_START:]
    _save(us, "us_logprices")
    _save(de, "de_logprices")
    mf = macro_final()
    _save(mf, "macro_final")
    last, panels = macro_realtime()
    _save(last, "macro_rt_last")
    _save(panels, "macro_rt_panels")
    cols = sorted(set(mf.columns) | set(last.columns))
    macro_groups(cols).to_frame().to_csv(C.PROCESSED / "macro_groups.csv", index_label="series")
    _save(recession().to_frame(), "usrec")
    print("processed snapshot written to", C.PROCESSED)


# ----------------------------------------------------------------------------
# Loaders used by the rest of the pipeline
# ----------------------------------------------------------------------------
def load_market(market: str) -> dict:
    lp = _load(f"{market.lower()}_logprices")
    lp.columns = lp.columns.astype(int)
    ts = term_structure(lp)
    ts["logprices"] = lp
    return ts


def load_macro(kind: str):
    if kind == "final":
        return _load("macro_final")
    if kind == "rt_last":
        return _load("macro_rt_last")
    if kind == "rt_panels":
        df = pd.read_csv(C.PROCESSED / "macro_rt_panels.csv.gz", index_col=0)
        df.index = pd.PeriodIndex(df.index, freq="M")
        return {pd.Period(v, freq="M"): g.drop(columns="vintage").dropna(axis=1, how="all") for v, g in df.groupby("vintage")}
    raise ValueError(kind)


def load_groups() -> pd.Series:
    return pd.read_csv(C.PROCESSED / "macro_groups.csv", index_col=0)["group"]


def load_recession() -> pd.Series:
    return _load("usrec")["USREC"]
