"""Every table and figure of the manuscript, generated from stored forecasts.

Run through `python run_all.py`. Outputs:
  results/tables/*.csv       machine-readable results
  paper/tables/*.tex         LaTeX tables included by paper/main.tex
  figures/*.pdf, *.png       figures included by paper/main.tex
  results/key_numbers.json   every number quoted in the text of the manuscript
"""
from __future__ import annotations

import json

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import data as D
from . import evaluation as E
from . import plotting as PL
from . import portfolio as P

plt = PL.plt
TEX = C.ROOT / "paper" / "tables"
TEX.mkdir(parents=True, exist_ok=True)
MATS = ["xr2", "xr3", "xr4", "xr5", "xr7", "xr10"]
MAT_HDR = ["2y", "3y", "4y", "5y", "7y", "10y", "EW"]
COMBO = "Combination"

# BBT (2021) published EW and 10-year R2_oos (Tables 1 and 2), i.e. before the corrigendum
BBT_EW_YIELDS = {"OLS (CP)": -17.7, "PCR-3": 1.0, "PLS-3": -20.2, "Ridge": -9.9, "Lasso": 2.3,
                 "Elastic net": 0.7, "GBRT": 8.9, "Random forest": 15.9, "Extra trees": 17.9,
                 "NN-1 (3)": 23.0, "NN-2 (7,7)": 23.1, "NN-3 (7,7,7)": 10.8}
BBT_EW_MACRO = {"PCA-8 + CP (LN)": 1.8, "PLS-8": -6.4, "Ridge": -15.4, "Lasso": 20.7, "Elastic net": 21.0,
                "GBRT": 26.2, "Random forest": 26.6, "Extra trees": 29.2, "NN hybrid-3 (32,16,8)": 32.5,
                "NN group-ensemble": 34.0}
BBT_10Y_YIELDS = {"OLS (CP)": -0.7, "PCR-3": 10.2, "Extra trees": 24.6, "NN-1 (3)": 26.4}
BBT_10Y_MACRO = {"PCA-8 + CP (LN)": 4.5, "Extra trees": 29.6, "NN group-ensemble": 36.3}
YMODELS = list(BBT_EW_YIELDS)
MMODELS = list(BBT_EW_MACRO)

KEY: dict = {}


def key(name, value):
    KEY[name] = None if value is None or (isinstance(value, float) and not np.isfinite(value)) else float(value)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def exists(name):
    return (C.FORECASTS / f"{name}.csv.gz").exists()


def load(name, market=None, combo=True):
    res = B.load(name)
    if combo:
        fc = res["forecasts"]
        ms = [m for m in fc if m != "HM"]
        fc[COMBO] = sum(fc[m] for m in ms) / len(ms)
    res["xr_full"] = D.load_market(market or name[:2])["xr"]
    return res


def fmt(v, p=None, digits=1):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    s = f"{v:.{digits}f}"
    if s.startswith("-"):
        s = "$-$" + s[1:]
    if p is not None and v > 0 and E.stars(p):
        s += "$^{" + E.stars(p) + "}$"
    return s


def write_tex(name, lines):
    (TEX / f"{name}.tex").write_text("\n".join(lines) + "\n")


def r2_rows(t, models, extra=None):
    out = []
    for m in models:
        if m not in t.index:
            continue
        r = t.loc[m]
        cells = [fmt(r[f"R2_{c}"], r[f"p_{c}"]) for c in MATS + ["EW"]]
        if extra is not None:
            cells.append(fmt(extra.get(m)))
        out.append(f"{m} & " + " & ".join(cells) + r" \\")
    return out


# ----------------------------------------------------------------------------
# Table 1 - replication (forward-rate levels, US, origins 1989:01-2017:12)
# ----------------------------------------------------------------------------
def table_replication():
    ty = E.r2_table(load("US_yields"), None, C.REPLICATION_END, YMODELS + [COMBO])
    tm = E.r2_table(load("US_macro"), None, C.REPLICATION_END, MMODELS + [COMBO])
    ty.to_csv(C.TABLES / "r2_replication_yields.csv")
    tm.to_csv(C.TABLES / "r2_replication_macro.csv")
    L = [r"\begin{tabular}{l*{7}{r}r}", r"\toprule",
         r" & \multicolumn{7}{c}{This study: corrected timing} & BBT \\",
         r"\cmidrule(lr){2-8}\cmidrule(lr){9-9}",
         "Model & " + " & ".join(MAT_HDR) + r" & EW \\", r"\midrule",
         r"\multicolumn{9}{l}{\emph{Panel A: forward rates (short rate and nine forwards)}} \\"]
    L += r2_rows(ty, YMODELS + [COMBO], BBT_EW_YIELDS)
    L += [r"\midrule", r"\multicolumn{9}{l}{\emph{Panel B: forward rates and 126 FRED-MD series (final vintage)}} \\"]
    L += r2_rows(tm, MMODELS + [COMBO], BBT_EW_MACRO)
    L += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_replication", L)
    for m, v in {**BBT_EW_YIELDS, **BBT_EW_MACRO}.items():
        key(f"bbt|{m}|EW", v)
    for tag, t in [("y", ty), ("m", tm)]:
        for m in t.index:
            for c in ["EW", "xr2", "xr10"]:
                key(f"rep_{tag}|{m}|{c}", t.loc[m, f"R2_{c}"])
                key(f"rep_{tag}|{m}|p_{c}", t.loc[m, f"p_{c}"])
    key("rep_y_n_negative_EW", int((ty.loc[YMODELS, "R2_EW"] < 0).sum()))
    key("rep_m_n_negative_EW", int((tm.loc[MMODELS, "R2_EW"] < 0).sum()))
    return ty, tm


# ----------------------------------------------------------------------------
# Table 2 - look-ahead experiment
# ----------------------------------------------------------------------------
def table_leak():
    rows = []
    sets = [("Forward rates", "US_leak", ["OLS (CP)", "PCR-3", "Extra trees", "NN-1 (3)"], BBT_EW_YIELDS, BBT_10Y_YIELDS),
            ("Fwd + macro", "US_leakmacro", ["PCA-8 + CP (LN)", "Extra trees", "NN group-ensemble"],
             BBT_EW_MACRO, BBT_10Y_MACRO)]
    for label, stem, models, bew, b10 in sets:
        if not exists(f"{stem}_leaky"):
            continue
        tl = E.r2_table(load(f"{stem}_leaky", "US", False), None, C.REPLICATION_END, models)
        corr_name = f"{stem}_correct" if exists(f"{stem}_correct") else ("US_macro" if "macro" in stem else "US_yields")
        tc = E.r2_table(load(corr_name, "US", False), None, C.REPLICATION_END, models)
        monthly = corr_name.endswith("_correct")
        for m in models:
            rows.append({"set": label, "model": m, "bbt_EW": bew.get(m), "bbt_10": b10.get(m),
                         "leaky_EW": tl.loc[m, "R2_EW"], "leaky_pEW": tl.loc[m, "p_EW"],
                         "correct_EW": tc.loc[m, "R2_EW"], "correct_pEW": tc.loc[m, "p_EW"],
                         "leaky_10": tl.loc[m, "R2_xr10"], "leaky_p10": tl.loc[m, "p_xr10"],
                         "correct_10": tc.loc[m, "R2_xr10"], "correct_p10": tc.loc[m, "p_xr10"],
                         "correct_monthly": monthly})
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLES / "leak_experiment.csv", index=False)
    clean = t[t["correct_monthly"]]
    gap = clean["leaky_EW"] - clean["correct_EW"]
    key("leak|avg_gap_EW", gap.mean())
    key("leak|min_gap_EW", gap.min())
    key("leak|max_gap_EW", gap.max())
    key("leak|max_leaky_EW", t["leaky_EW"].max())
    key("leak|all_monthly", float(t["correct_monthly"].all()))
    L = [r"\begin{tabular}{ll*{6}{r}}", r"\toprule",
         r" & & \multicolumn{3}{c}{EW portfolio} & \multicolumn{3}{c}{10-year bond} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Inputs & Model & BBT & Leaky & Correct & BBT & Leaky & Correct \\", r"\midrule"]
    prev = None
    for _, r in t.iterrows():
        lab = r["set"] if r["set"] != prev else ""
        if prev is not None and r["set"] != prev:
            L.append(r"\addlinespace")
        prev = r["set"]
        dag = "" if r["correct_monthly"] else r"$^{\dagger}$"
        L.append(f"{lab} & {r['model']} & {fmt(r['bbt_EW'])} & {fmt(r['leaky_EW'], r['leaky_pEW'])} & "
                 f"{fmt(r['correct_EW'], r['correct_pEW'])}{dag} & {fmt(r['bbt_10'])} & "
                 f"{fmt(r['leaky_10'], r['leaky_p10'])} & {fmt(r['correct_10'], r['correct_p10'])}{dag} \\\\")
        for c in ["leaky_EW", "correct_EW", "leaky_10", "correct_10"]:
            key(f"leak|{r['model']}|{r['set']}|{c}", r[c])
    L += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_leak", L)
    return t


# ----------------------------------------------------------------------------
# Table 3 - stationary inputs and extensions (EW R2_oos)
# ----------------------------------------------------------------------------
EXT_Y = ["PCR-3", "Lasso", "GBRT", "Random forest", "Extra trees", "NN-1 (3)", "NN-2 (7,7)", COMBO]
EXT_M = ["PCA-8 + CP (LN)", "Elastic net", "GBRT", "Random forest", "Extra trees", "NN hybrid-3 (32,16,8)",
         "NN group-ensemble", COMBO]


def table_extensions():
    cols = [  # (label, spec, start, end, column-group)
        ("Levels", "US_{s}", None, C.REPLICATION_END, "US 1989--2017"),
        ("Spreads", "US_{s}_spread", None, C.REPLICATION_END, "US 1989--2017"),
        ("Spreads", "US_{s}_spread", C.POST_START, None, "US 2018--2024"),
        ("Levels", "DE_{s}", None, None, "Germany 1989--2025"),
        ("Spreads", "DE_{s}_spread", None, None, "Germany 1989--2025"),
        ("Spreads", "DE_{s}_spread", C.POST_START, None, "Germany 2018--2025"),
    ]
    out = []
    for s, models in [("yields", EXT_Y), ("macro", EXT_M)]:
        for lab, spec, st, en, grp in cols:
            name = spec.format(s=s)
            if not exists(name):
                continue
            t = E.r2_table(load(name), st, en, models)
            for m in models:
                if m in t.index:
                    out.append({"set": s, "model": m, "group": grp, "inputs": lab, "R2_EW": t.loc[m, "R2_EW"],
                                "p_EW": t.loc[m, "p_EW"], "R2_xr10": t.loc[m, "R2_xr10"],
                                "p_xr10": t.loc[m, "p_xr10"], "n": t.loc[m, "n"]})
    df = pd.DataFrame(out)
    df.to_csv(C.TABLES / "extensions_r2.csv", index=False)
    colkeys = [(c[4], c[0]) for c in cols]
    L = [r"\begin{tabular}{l*{6}{r}}", r"\toprule",
         r" & \multicolumn{2}{c}{US, 1989--2017} & US, 2018--24 & \multicolumn{2}{c}{Germany, 1989--2025} & DE, 2018--25 \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}",
         r"Model & Levels & Spreads & Spreads & Levels & Spreads & Spreads \\", r"\midrule"]
    for s, models, title in [("yields", EXT_Y, "Panel A: forward-rate information only"),
                             ("macro", EXT_M, "Panel B: forward rates and macro information")]:
        L.append(r"\multicolumn{7}{l}{\emph{" + title + r"}} \\")
        for m in models:
            cells = []
            for grp, lab in colkeys:
                r = df[(df.set == s) & (df.model == m) & (df.group == grp) & (df.inputs == lab)]
                cells.append(fmt(r.R2_EW.iloc[0], r.p_EW.iloc[0]) if len(r) else "--")
                if len(r):
                    key(f"ext|{s}|{m}|{grp}|{lab}|EW", r.R2_EW.iloc[0])
                    key(f"ext|{s}|{m}|{grp}|{lab}|10", r.R2_xr10.iloc[0])
                    key(f"ext|{s}|{m}|{grp}|{lab}|pEW", r.p_EW.iloc[0])
            L.append(f"{m} & " + " & ".join(cells) + r" \\")
        if s == "yields":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_extensions", L)
    return df


# ----------------------------------------------------------------------------
# Table 4 - real-time macro data
# ----------------------------------------------------------------------------
def table_realtime():
    if not (exists("US_macro_rt_spread") and exists("US_macro_spread")):
        return None
    models = EXT_M
    tf = E.r2_table(load("US_macro_spread"), C.RT_START, None, models)
    tr = E.r2_table(load("US_macro_rt_spread"), C.RT_START, None, models)
    ty = E.r2_table(load("US_yields_spread"), C.RT_START, None, ["Extra trees", COMBO])
    L = [r"\begin{tabular}{l*{4}{r}}", r"\toprule",
         r" & \multicolumn{2}{c}{EW portfolio} & \multicolumn{2}{c}{10-year bond} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Model & Revised & Real time & Revised & Real time \\", r"\midrule"]
    rows = []
    for m in models:
        L.append(f"{m} & {fmt(tf.loc[m, 'R2_EW'], tf.loc[m, 'p_EW'])} & {fmt(tr.loc[m, 'R2_EW'], tr.loc[m, 'p_EW'])} & "
                 f"{fmt(tf.loc[m, 'R2_xr10'], tf.loc[m, 'p_xr10'])} & {fmt(tr.loc[m, 'R2_xr10'], tr.loc[m, 'p_xr10'])} \\\\")
        rows.append({"model": m, "revised_EW": tf.loc[m, "R2_EW"], "rt_EW": tr.loc[m, "R2_EW"],
                     "revised_10": tf.loc[m, "R2_xr10"], "rt_10": tr.loc[m, "R2_xr10"]})
        key(f"rt|{m}|revised_EW", tf.loc[m, "R2_EW"])
        key(f"rt|{m}|rt_EW", tr.loc[m, "R2_EW"])
        key(f"rt|{m}|revised_10", tf.loc[m, "R2_xr10"])
        key(f"rt|{m}|rt_10", tr.loc[m, "R2_xr10"])
    d = pd.DataFrame(rows).set_index("model").drop(index=COMBO)
    key("rt|avg_drop_EW", (d["revised_EW"] - d["rt_EW"]).mean())
    key("rt|avg_drop_10", (d["revised_10"] - d["rt_10"]).mean())
    key("rt|n_pos_rt_10", int((d["rt_10"] > 0).sum()))
    key("rt|n_models", len(d))
    L += [r"\midrule", r"\multicolumn{5}{l}{\emph{Memo: forward spreads only (no macro data)}} \\"]
    for m in ["Extra trees", COMBO]:
        L.append(f"{m} & \\multicolumn{{2}}{{c}}{{{fmt(ty.loc[m, 'R2_EW'], ty.loc[m, 'p_EW'])}}} & "
                 f"\\multicolumn{{2}}{{c}}{{{fmt(ty.loc[m, 'R2_xr10'], ty.loc[m, 'p_xr10'])}}} \\\\")
        key(f"rt|yields|{m}|EW", ty.loc[m, "R2_EW"])
        key(f"rt|yields|{m}|10", ty.loc[m, "R2_xr10"])
    L += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_realtime", L)
    pd.DataFrame(rows).to_csv(C.TABLES / "realtime_vs_revised.csv", index=False)
    return rows


# ----------------------------------------------------------------------------
# Table 5 - economic value
# ----------------------------------------------------------------------------
ECON_MODELS = [("yields", "PCR-3"), ("yields", "Extra trees"), ("yields", "NN-1 (3)"), ("yields", COMBO),
               ("macro", "Extra trees"), ("macro", "NN group-ensemble"), ("macro", COMBO)]


def econ_panel(market, design, n, start=None, end=None):
    lp = D.load_market(market)["logprices"]
    out = []
    strat_all = {}
    for s in ["yields", "macro"]:
        name = f"{market}_{s}{design}"
        if not exists(name):
            continue
        res = load(name, market)
        models = [m for (ss, m) in ECON_MODELS if ss == s]
        t, strat = P.evaluate(res, lp, models, n, start, end)
        for m in t.index:
            if s == "macro" and m in ("HM", "Buy & hold"):
                continue
            lab = m if m in ("HM", "Buy & hold") else f"{m} [{'fwd' if s == 'yields' else 'fwd+macro'}]"
            out.append({"model": lab, **t.loc[m].to_dict()})
            strat_all[lab] = strat[m]
    if not out:
        return pd.DataFrame(), {}
    return pd.DataFrame(out).set_index("model"), strat_all


def table_econ(n=10):
    panels = [("US", "1990--2025", None, None), ("US", "2019--2025", "2019-01", None), ("DE", "1990--2025", None, None)]
    tabs = {}
    L = [r"\begin{tabular}{l*{7}{r}}", r"\toprule",
         r"Strategy & Mean & Vol & Sharpe & Max DD & Turnover & $\Delta$CER$_0$ & Break-even \\",
         r" & (\%) & (\%) & & (\%) & (\(\times\)/yr) & (bp) & (bp) \\", r"\midrule"]
    for mk, lab, st, en in panels:
        t, strat = econ_panel(mk, "_spread", n, st, en)
        if t.empty:
            continue
        tabs[(mk, lab)] = (t, strat)
        t.to_csv(C.TABLES / f"econ_{mk}_{lab.replace('--', '_')}_{n}y.csv")
        L.append(r"\multicolumn{8}{l}{\emph{" + ("United States" if mk == "US" else "Germany") + f", {lab}" + r"}} \\")
        for m, r in t.iterrows():
            be = "--" if m == "HM" else ("$>$500" if np.isinf(r["breakeven_bps"]) else fmt(r["breakeven_bps"], digits=0))
            dc = "--" if m == "HM" else fmt(r["cer_gain_0"], r["p_cer"], 0)
            L.append(f"{m.replace('&', chr(92) + '&')} & {fmt(100 * r['mean'])} & {fmt(100 * r['vol'])} & {fmt(r['sharpe'], digits=2)} & "
                     f"{fmt(100 * r['mdd'])} & {fmt(r['turnover'], digits=1)} & {dc} & {be} \\\\")
            for c in ["sharpe", "mdd", "cer_gain_0", "cer_gain_5", "breakeven_bps", "p_cer", "turnover", "mean", "vol"]:
                key(f"econ|{mk}|{lab}|{n}|{m}|{c}", r[c])
        L.append(r"\addlinespace")
    L = L[:-1] + [r"\bottomrule", r"\end{tabular}"]
    write_tex(f"tab_econ_{n}y", L)
    return tabs


# ----------------------------------------------------------------------------
# Annex tables
# ----------------------------------------------------------------------------
def annex_full_tables():
    groups = {
        "us": [("US_yields_spread", "US, forward spreads, 1989--2024", YMODELS),
               ("US_macro_spread", "US, forward spreads and macro, 1989--2024", MMODELS),
               ("US_macro_rt_spread", "US, forward spreads and real-time macro, 2000--2024", MMODELS)],
        "de": [("DE_yields_spread", "Germany, forward spreads, 1989--2025", YMODELS),
               ("DE_macro_spread", "Germany, forward spreads and US macro, 1989--2025", MMODELS)],
    }
    for tag, specs in groups.items():
        L = [r"\begin{tabular}{l*{7}{r}}", r"\toprule", "Model & " + " & ".join(MAT_HDR) + r" \\", r"\midrule"]
        first = True
        for name, title, models in specs:
            if not exists(name):
                continue
            t = E.r2_table(load(name), None, None, models + [COMBO])
            t.to_csv(C.TABLES / f"r2_full_{name}.csv")
            if not first:
                L.append(r"\midrule")
            first = False
            L.append(r"\multicolumn{8}{l}{\emph{" + title + r"}} \\")
            L += r2_rows(t, models + [COMBO])
        L += [r"\bottomrule", r"\end{tabular}"]
        write_tex(f"tab_annex_full_{tag}", L)


def annex_cycle():
    rec = D.load_recession()
    L = [r"\begin{tabular}{l*{4}{r}}", r"\toprule",
         r" & \multicolumn{2}{c}{EW portfolio} & \multicolumn{2}{c}{10-year bond} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Model & Expansion & Recession & Expansion & Recession \\",
         r"\midrule"]
    rows = []
    for name, models, title in [("US_yields_spread", EXT_Y, "Forward spreads"),
                                ("US_macro_spread", EXT_M, "Forward spreads and macro")]:
        if not exists(name):
            continue
        res = load(name)
        te = E.r2_table(res, None, None, models, mask=(rec == 0))
        tr = E.r2_table(res, None, None, models, mask=(rec == 1))
        L.append(r"\multicolumn{5}{l}{\emph{" + title + r"}} \\")
        for m in models:
            L.append(f"{m} & {fmt(te.loc[m, 'R2_EW'], te.loc[m, 'p_EW'])} & {fmt(tr.loc[m, 'R2_EW'], tr.loc[m, 'p_EW'])} & "
                     f"{fmt(te.loc[m, 'R2_xr10'], te.loc[m, 'p_xr10'])} & {fmt(tr.loc[m, 'R2_xr10'], tr.loc[m, 'p_xr10'])} \\\\")
            rows.append({"spec": name, "model": m, "exp_EW": te.loc[m, "R2_EW"], "rec_EW": tr.loc[m, "R2_EW"],
                         "exp_10": te.loc[m, "R2_xr10"], "rec_10": tr.loc[m, "R2_xr10"], "n_rec": tr.loc[m, "n"]})
            key(f"cycle|{name}|{m}|exp_EW", te.loc[m, "R2_EW"])
            key(f"cycle|{name}|{m}|rec_EW", tr.loc[m, "R2_EW"])
        key(f"cycle|{name}|n_rec", tr["n"].iloc[0])
    L += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_annex_cycle", L)
    pd.DataFrame(rows).to_csv(C.TABLES / "cycle_r2.csv", index=False)


def annex_subperiods():
    """EW R2 by decade-like subperiods for the spread design (US)."""
    periods = [("1989-01", "1999-12"), ("2000-01", "2007-12"), ("2008-01", "2017-12"), ("2018-01", "2024-12")]
    rows = []
    for name, models in [("US_yields_spread", EXT_Y), ("US_macro_spread", EXT_M)]:
        if not exists(name):
            continue
        res = load(name)
        for st, en in periods:
            t = E.r2_table(res, st, en, models)
            for m in models:
                rows.append({"spec": name, "model": m, "period": f"{st[:4]}--{en[:4]}", "R2_EW": t.loc[m, "R2_EW"],
                             "p_EW": t.loc[m, "p_EW"]})
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / "subperiod_r2.csv", index=False)
    if df.empty:
        return df
    L = [r"\begin{tabular}{l*{4}{r}}", r"\toprule",
         "Model & " + " & ".join(f"{a[:4]}--{b[:4]}" for a, b in periods) + r" \\", r"\midrule"]
    for name, title in [("US_yields_spread", "Forward spreads"), ("US_macro_spread", "Forward spreads and macro")]:
        d = df[df.spec == name]
        if d.empty:
            continue
        L.append(r"\multicolumn{5}{l}{\emph{" + title + r"}} \\")
        for m in d.model.unique():
            cells = [fmt(r.R2_EW, r.p_EW) for _, r in d[d.model == m].iterrows()]
            L.append(f"{m} & " + " & ".join(cells) + r" \\")
            for (_, r) in d[d.model == m].iterrows():
                key(f"sub|{name}|{m}|{r.period}", r.R2_EW)
    L += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_annex_subperiods", L)
    return df


def annex_hyper():
    """How often each NN configuration was selected by validation."""
    rows = []
    for name in ["US_yields_spread", "US_macro_spread", "DE_yields_spread", "DE_macro_spread"]:
        if not exists(name):
            continue
        d = pd.read_csv(C.FORECASTS / f"{name}_diag.csv")
        d = d[d["model"].str.startswith("NN")]
        for m, g in d.groupby("model"):
            rows.append({"spec": name, "model": m, "refits": len(g),
                         "share_dropout": float((g["cfg_dropout"] > 0).mean()),
                         "median_l2": float(g["cfg_l2"].median())})
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES / "nn_hyperparameters.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_cumsse():
    rec = D.load_recession()
    ry, rm = load("US_yields_spread"), load("US_macro_spread")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    series = [("Extra trees [fwd]", ry, "Extra trees", PL.SERIES[0]),
              ("NN group-ensemble [fwd+macro]", rm, "NN group-ensemble", PL.SERIES[1]),
              ("Combination [fwd+macro]", rm, COMBO, PL.SERIES[2])]
    for ax, col, title in [(axes[0], "xr2", "2-year bond"), (axes[1], "xr10", "10-year bond")]:
        PL.shade_recessions(ax, rec, pd.Period("1989-01", "M"), pd.Period("2024-12", "M"))
        ax.axhline(0, color=PL.GREY, lw=0.8)
        for lab, res, m, color in series:
            s = E.cum_sse_diff(res, m, col) * 1e4  # squared percentage points
            ax.plot(s.index.to_timestamp(), s.to_numpy(), color=color, lw=1.4, label=lab)
        ax.axvline(pd.Timestamp("2018-01-01"), color=PL.TEXT2, lw=0.7, ls=(0, (3, 2)))
        ax.text(pd.Timestamp("2018-04-01"), 0.97, "post-BBT\nsample", transform=ax.get_xaxis_transform(),
                fontsize=6.8, color=PL.TEXT2, va="top")
        ax.xaxis.set_major_locator(mdates.YearLocator(8))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_title(title, loc="left", color=PL.TEXT)
    axes[0].set_ylabel("Cumulative SSE(HM) $-$ SSE(model), %$^2$")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7.2, bbox_to_anchor=(0.5, 1.04), handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"fig_cumsse.{ext}")
    plt.close(fig)


def fig_leak(t):
    if t is None or t.empty:
        return
    d = t.copy()
    d["label"] = d["model"] + np.where(d["set"].str.contains("macro"), " [fwd+macro]", " [fwd]")
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    y = np.arange(len(d))[::-1]
    h = 0.38
    bars = [(y + h / 2, d["leaky_EW"], PL.SERIES[1], "Leaky timing (original BBT)"),
            (y - h / 2, d["correct_EW"], PL.SERIES[0], "Correct timing")]
    for yy, v, color, lab in bars:
        ax.barh(yy, v, height=h - 0.05, color=color, label=lab)
        for yi, vi in zip(yy, v):
            ax.text(vi + (0.8 if vi >= 0 else -0.8), yi, f"{vi:.1f}".replace("-", "\u2212"), va="center",
                    ha="left" if vi >= 0 else "right", fontsize=6.8, color=PL.TEXT)
    lo = min(d["leaky_EW"].min(), d["correct_EW"].min())
    hi = max(d["leaky_EW"].max(), d["correct_EW"].max(), 0)
    ax.set_xlim(lo - 9, hi + 7)
    ax.axvline(0, color=PL.GREY, lw=0.8)
    ax.set_yticks(y, d["label"])
    ax.grid(axis="x", color=PL.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"Out-of-sample $R^2$, EW portfolio (%), forecasts 1989-2017")
    hd, lb = ax.get_legend_handles_labels()
    fig.legend(hd, lb, loc="upper center", ncol=2, fontsize=7.2, bbox_to_anchor=(0.6, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"fig_leak.{ext}")
    plt.close(fig)


def fig_strategy(tabs):
    if ("US", "1990--2025") not in tabs:
        return
    rec = D.load_recession()
    _, strat = tabs[("US", "1990--2025")]
    show = [("HM", PL.GREY), ("Extra trees [fwd]", PL.SERIES[0]), ("NN group-ensemble [fwd+macro]", PL.SERIES[1]),
            ("Combination [fwd+macro]", PL.SERIES[2])]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    PL.shade_recessions(ax, rec, pd.Period("1990-01", "M"), pd.Period("2025-01", "M"))
    for lab, color in show:
        if lab not in strat:
            continue
        r = strat[lab]["ret"]
        w = np.exp(r.cumsum())
        x = w.index.to_timestamp()
        ax.plot(x, w.to_numpy(), color=color, lw=1.4 if lab != "HM" else 1.1, label=lab.replace(" [", "\n[") if False else lab)
    ax.set_ylabel("Growth of 1 in excess of the 1-year bond")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"fig_strategy.{ext}")
    plt.close(fig)


def fig_importance():
    name = "US_macro_spread"
    if not exists(name):
        return
    d = pd.read_csv(C.FORECASTS / f"{name}_diag.csv")
    d = d[d["model"] == "NN group-ensemble"].copy()
    cols = [c for c in d.columns if c.startswith("imp_")]
    imp = d.set_index(pd.PeriodIndex(d["refit"], freq="M").year)[cols].fillna(0)
    imp = imp.div(imp.sum(1), axis=0)
    macro = [c for c in cols if c != "imp_fwd"]
    top = list(imp[macro].mean().sort_values(ascending=False).index[:3])
    names = {f"imp_g{g}": n for g, n in C.GROUP_NAMES.items()}
    names["imp_g0"] = "Unclassified"
    groups = {"Forward spreads": ["imp_fwd"]}
    groups.update({names[c]: [c] for c in top})
    groups["Other macro groups"] = [c for c in macro if c not in top]
    data = pd.DataFrame({k: imp[[c for c in v if c in imp]].sum(1) for k, v in groups.items()})
    data.to_csv(C.TABLES / "nn_group_importance.csv")
    avg = data.mean()
    for k, v in avg.items():
        key(f"imp|{k}", v)
    colors = [PL.SERIES[0], PL.SERIES[1], PL.SERIES[2], PL.SERIES[3], "#c9c9c9"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    bottom = np.zeros(len(data))
    for (k, c) in zip(data.columns, colors):
        ax.bar(data.index, data[k], bottom=bottom, color=c, width=0.8, label=k, edgecolor="white", linewidth=0.6)
        bottom += data[k].to_numpy()
    ax.set_ylim(0, 1)
    ax.set_xlim(data.index.min() - 0.7, data.index.max() + 0.7)
    ax.set_axisbelow(True)
    ax.set_ylabel("Share of input sensitivity")
    ax.set_xlabel("Re-estimation year")
    ax.legend(ncol=5, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1.2,
              columnspacing=0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"fig_importance.{ext}")
    plt.close(fig)


def weights_before_2022():
    """Average 10-year bond weight on positions opened in 2021 (held into the 2022 sell-off)."""
    for s, models in [("yields", ["HM", "PCR-3", "Extra trees", "NN-1 (3)"]),
                      ("macro", ["Extra trees", "NN group-ensemble", COMBO])]:
        res = load(f"US_{s}_spread", "US")
        s2 = P.ewma_variance(res["xr_full"]["xr10"], res["realised"].index)
        for m in models:
            w = (res["forecasts"][m]["xr10"] / (C.GAMMA * s2)).clip(C.W_MIN, C.W_MAX)
            key(f"w2021|{s}|{m}", w.loc["2021-01":"2021-12"].mean())


def sample_facts():
    us, de = D.load_market("US"), D.load_market("DE")
    for tag, mk in [("US", us), ("DE", de)]:
        xr = mk["xr"].dropna()
        key(f"data|{tag}|start", xr.index[0].year + (xr.index[0].month - 1) / 12)
        key(f"data|{tag}|nobs", len(xr))
        key(f"data|{tag}|mean10", 100 * xr["xr10"].mean())
        key(f"data|{tag}|sd10", 100 * xr["xr10"].std())
        key(f"data|{tag}|mean2", 100 * xr["xr2"].mean())
        key(f"data|{tag}|ac12_10", xr["xr10"].autocorr(12))
        key(f"data|{tag}|ac1_10", xr["xr10"].autocorr(1))
    key("data|corr_US_DE_10", us["xr"]["xr10"].corr(de["xr"]["xr10"]))
    # non-stationarity: first training window versus out-of-sample period (US)
    pre, oos = slice(None, "1988-12"), slice(C.OOS_START, C.REPLICATION_END)
    key("data|US|y1_pre", 100 * us["y1"].loc[pre].mean())
    key("data|US|y1_oos", 100 * us["y1"].loc[oos].mean())
    key("data|US|mean10_pre", 100 * us["xr"]["xr10"].loc[pre].mean())
    key("data|US|mean10_oos", 100 * us["xr"]["xr10"].loc[oos].mean())
    key("data|US|y1_start_oos", 100 * us["y1"].loc[C.OOS_START])
    key("data|US|y1_min_oos", 100 * us["y1"].loc[C.OOS_START:].min())
    mf = D.load_macro("final")
    key("data|n_macro", mf.shape[1])
    key("data|n_vintages", len(D.load_macro("rt_last")))


def build_all():
    sample_facts()
    table_replication()
    t = table_leak()
    table_extensions()
    table_realtime()
    tabs = table_econ(10)
    table_econ(2)
    annex_full_tables()
    annex_cycle()
    annex_subperiods()
    annex_hyper()
    weights_before_2022()
    fig_cumsse()
    fig_leak(t)
    fig_strategy(tabs)
    fig_importance()
    (C.RESULTS / "key_numbers.json").write_text(json.dumps(KEY, indent=1, sort_keys=True))
    print(f"report built: {len(KEY)} key numbers, tables in {TEX}, figures in {C.FIGURES}")
