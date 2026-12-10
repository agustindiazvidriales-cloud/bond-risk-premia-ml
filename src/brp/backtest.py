"""Recursive out-of-sample forecasting engine.

Timing convention. At the end of month T the investor observes yields up to T
and, for every past origin s, the realised one-year excess return xr_{s->s+12}
only if s + 12 <= T. The "correct" protocol therefore estimates models on
origins s <= T - 12. The "leaky" protocol (the timing behind the original,
uncorrected BBT results) uses s <= T - 1, i.e. it trains on returns that are
realised up to 11 months after the forecast date.

Validation. The in-sample block is split 85/15 in time order. Under the
correct protocol the first 11 observations after the training block are
dropped (embargo), so that no training target overlaps a validation target.
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from . import data as D


@dataclass
class Spec:
    name: str
    market: str                      # "US" or "DE"
    macro: str | None = None         # None, "final" or "rt"
    timing: str = "correct"          # "correct" or "leaky"
    refit_every: int = C.REFIT_EVERY
    start: str = C.OOS_START
    end: str = C.US_END
    models: object = None            # callable returning a list of model objects
    inputs: str = "level"            # "level": y(1), f(2..10) as in BBT; "spread": f(n) - y(1), n = 2..10
    notes: dict = field(default_factory=dict)


class Scaler:
    def fit(self, X):
        self.mu = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X, clip=5.0):
        Z = (X - self.mu) / self.sd
        Z = np.clip(Z, -clip, clip)
        return np.nan_to_num(Z, nan=0.0)


def _macro_block(spec, T, eligible, block, cache):
    """Macro inputs for the in-sample origins and for the forecast origins."""
    if spec.macro == "final":
        mf = cache["final"]
        cols = mf.columns
        return mf.reindex(eligible)[cols], mf.reindex(block)[cols]
    if spec.macro == "rt":
        panel = cache["panels"][T]
        last = cache["last"]
        # one-month publication lag: origin s uses the observation for month s-1
        Xin = panel.reindex(eligible - 1)
        Xin.index = eligible
        Xout = last.reindex(block).reindex(columns=panel.columns)
        return Xin, Xout
    raise ValueError(spec.macro)


def run(spec: Spec, verbose: bool = True) -> dict:
    mk = D.load_market(spec.market)
    Y, F = mk["xr"], mk["fwd"]
    if spec.inputs == "spread":  # stationary representation: forward spreads over the 1-year yield
        F = F.drop(columns="f1").sub(F["f1"], axis=0).add_prefix("s_")
    cache = {}
    if spec.macro == "final":
        cache["final"] = D.load_macro("final")
    elif spec.macro == "rt":
        cache["panels"] = D.load_macro("rt_panels")
        cache["last"] = D.load_macro("rt_last")
    groups_all = D.load_groups()

    origins = pd.period_range(spec.start, spec.end, freq="M")
    valid = Y.dropna().index.intersection(F.dropna().index)
    lag = C.HORIZON if spec.timing == "correct" else 1
    embargo = C.EMBARGO if spec.timing == "correct" else 0

    # checkpoint after every re-estimation so an interrupted run resumes where it stopped
    ckpt = C.FORECASTS / f"_ckpt_{spec.name}.pkl"
    preds, diag, done = {}, [], set()
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            preds, diag, done = pickle.load(f)
    t0 = time.time()
    refits = origins[:: spec.refit_every]
    for r, T in enumerate(refits):
        if str(T) in done:
            continue
        block = origins[(origins >= T) & (origins < T + spec.refit_every)]
        eligible = valid[valid <= T - lag]
        Xf_in, Xf_out = F.reindex(eligible), F.reindex(block)
        if spec.macro:
            Xm_in, Xm_out = _macro_block(spec, T, eligible, block, cache)
            keep = Xm_in.notna().sum() >= 24
            Xm_in, Xm_out = Xm_in.loc[:, keep], Xm_out.loc[:, keep]
            X_in = np.column_stack([Xf_in.to_numpy(), Xm_in.to_numpy()])
            X_out = np.column_stack([Xf_out.to_numpy(), Xm_out.to_numpy()])
            mcols = list(Xm_in.columns)
        else:
            X_in, X_out, mcols = Xf_in.to_numpy(), Xf_out.to_numpy(), []
        Yin = Y.reindex(eligible).to_numpy()
        n = len(eligible)
        n_tr = int(round(C.TRAIN_FRACTION * n))
        tr, va = slice(0, n_tr), slice(n_tr + embargo, n)
        meta = {
            "fwd_idx": list(range(F.shape[1])),
            "macro_idx": list(range(F.shape[1], F.shape[1] + len(mcols))),
            "groups": [int(groups_all.get(c, 0)) for c in mcols],
            "seed": 1000 + T.year * 13 + T.month,
        }
        # scalers: training block (tuned models) or full in-sample block (untuned)
        sx_tr, sy_tr = Scaler().fit(X_in[tr]), Scaler().fit(Yin[tr])
        sx_all, sy_all = Scaler().fit(X_in), Scaler().fit(Yin)
        for m in spec.models():
            if m.needs_validation:
                m.fit(sx_tr.transform(X_in[tr]), sy_tr.transform(Yin[tr], clip=1e9),
                      sx_tr.transform(X_in[va]), sy_tr.transform(Yin[va], clip=1e9), meta)
                p = m.predict(sx_tr.transform(X_out)) * sy_tr.sd + sy_tr.mu
            else:
                m.fit(sx_all.transform(X_in), sy_all.transform(Yin, clip=1e9), None, None, meta)
                p = m.predict(sx_all.transform(X_out)) * sy_all.sd + sy_all.mu
            preds.setdefault(m.name, []).append(pd.DataFrame(p, index=block, columns=Y.columns))
            rec = {"refit": str(T), "model": m.name, "n_in": n, "n_train": n_tr,
                   "n_val": max(0, n - n_tr - embargo)}
            if getattr(m, "config_", None):
                rec.update({f"cfg_{k}": v for k, v in m.config_.items()})
            if getattr(m, "alpha_", None) is not None:
                rec["cfg_alpha_mean"] = float(np.mean(m.alpha_))
            imp = getattr(m, "importance_", None)
            if imp is not None:
                labels = ["fwd"] * F.shape[1] + [f"g{g}" for g in meta["groups"]]
                s = pd.Series(imp, index=labels).groupby(level=0).sum()
                s = s / s.sum() if s.sum() > 0 else s
                rec.update({f"imp_{k}": v for k, v in s.items()})
            diag.append(rec)
        done.add(str(T))
        with open(ckpt, "wb") as f:
            pickle.dump((preds, diag, done), f)
        if verbose:
            print(f"[{spec.name}] refit {T} ({r + 1}/{len(refits)}) n_in={n} "
                  f"elapsed {time.time() - t0:,.0f}s", flush=True)

    fc = {k: pd.concat(v).sort_index() for k, v in preds.items()}
    # historical-mean benchmark, updated every month with realised returns only
    hm = pd.DataFrame(index=origins, columns=Y.columns, dtype=float)
    for t in origins:
        hm.loc[t] = Y.loc[valid[valid <= t - lag]].mean().to_numpy()
    fc["HM"] = hm
    return {"forecasts": fc, "realised": Y.reindex(origins), "diag": pd.DataFrame(diag), "spec": spec}


# ----------------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------------
def save(res: dict) -> None:
    name = res["spec"].name
    long = []
    for m, df in res["forecasts"].items():
        d = df.copy()
        d.insert(0, "model", m)
        long.append(d)
    real = res["realised"].copy()
    real.insert(0, "model", "REALISED")
    out = pd.concat(long + [real])
    out.index = out.index.astype(str)
    out.to_csv(C.FORECASTS / f"{name}.csv.gz", index_label="origin", float_format="%.8g")
    res["diag"].sort_values(["refit", "model"], kind="stable").to_csv(C.FORECASTS / f"{name}_diag.csv", index=False)
    ckpt = C.FORECASTS / f"_ckpt_{name}.pkl"
    if ckpt.exists():
        ckpt.unlink()


def load(name: str) -> dict:
    df = pd.read_csv(C.FORECASTS / f"{name}.csv.gz", index_col=0)
    df.index = pd.PeriodIndex(df.index, freq="M")
    out = {m: g.drop(columns="model").astype(float) for m, g in df.groupby("model", sort=False)}
    real = out.pop("REALISED")
    diag_path = C.FORECASTS / f"{name}_diag.csv"
    diag = pd.read_csv(diag_path) if diag_path.exists() else None
    return {"forecasts": out, "realised": real, "diag": diag}
