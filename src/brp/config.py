"""Project-wide settings for the bond risk premia replication.

Every number that shapes the empirical design lives here so the manuscript,
the code and the robustness checks can be traced back to a single place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FORECASTS = RESULTS / "forecasts"
TABLES = RESULTS / "tables"
FIGURES = ROOT / "figures"

for _p in (PROCESSED, RESULTS, FORECASTS, TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Sample design (Bianchi, Buchner & Tamoni, 2021, Section 3)
# ----------------------------------------------------------------------------
MATURITIES = [2, 3, 4, 5, 7, 10]          # bonds whose 1-year excess returns we forecast
FWD_MATURITIES = list(range(1, 11))       # y(1) and forwards f(2)..f(10) as predictors
HORIZON = 12                              # one-year holding period, in months

US_START = "1971-08"                      # first 10-year note issued in Sept 1971
DE_START = "1972-09"                      # first month of the Bundesbank Svensson curve

# Forecast origins t (forecast made at the end of month t for t -> t+12).
# BBT's first forecast is made in 1989-01 and the paper's sample ends with the
# return realised in 2018-12, i.e. the last origin is 2017-12.
OOS_START = "1989-01"
REPLICATION_END = "2017-12"               # replication window: origins 1989-01 .. 2017-12
POST_START = "2018-01"                    # post-publication window: realisations 2019-01 ..
US_END = "2024-12"                        # last origin with a realised return (LW ends 2025-12)
DE_END = "2025-11"                        # Bundesbank curve ends 2026-11
RT_START = "2000-01"                      # first annual refit with a FRED-MD vintage

TRAIN_FRACTION = 0.85                     # 85% training / 15% validation (BBT)
EMBARGO = HORIZON - 1                     # observations dropped between train and validation
REFIT_EVERY = 12                          # models re-estimated every January

SEEDS = [11, 23, 37, 41, 53, 67, 79, 83]  # network initialisations per configuration

# ----------------------------------------------------------------------------
# Portfolio evaluation (BBT Section 6, Thornton & Valente 2012)
# ----------------------------------------------------------------------------
GAMMA = 5.0                               # relative risk aversion
W_MIN, W_MAX = -1.0, 2.0                  # weight bounds on the risky bond
EWMA_ALPHA = 0.05                         # decay of the rolling variance estimator
TC_BPS = [0, 2, 5, 10]                    # one-way transaction costs (bp of notional)

# ----------------------------------------------------------------------------
# FRED-MD group classification (McCracken & Ng, 2016)
# ----------------------------------------------------------------------------
GROUP_NAMES = {
    1: "Output & income",
    2: "Labour market",
    3: "Housing",
    4: "Consumption, orders & inventories",
    5: "Money & credit",
    6: "Interest & exchange rates",
    7: "Prices",
    8: "Stock market",
}

# Series that appear in old vintages but not in the current appendix.
EXTRA_GROUPS = {
    "AMBSL": 5, "MZMSL": 5, "IPB51222S": 1,
    "CUUR0000SA0L2": 7, "CUUR0000SAD": 7, "PPICRM": 7, "PPIFCG": 7,
    "PPIFGS": 7, "PPIITM": 7, "NAPMPRI": 7,
    "NAPM": 4, "NAPMNOI": 4, "NAPMSDI": 4, "NAPMII": 4,
    "NAPMPI": 1, "NAPMEI": 2,
    "S&P: indust": 8, "VXOCLSx": 8, "TWEXMMTH": 6,
}

FINAL_VINTAGE = "2026-10"                 # latest FRED-MD vintage at the time of writing
