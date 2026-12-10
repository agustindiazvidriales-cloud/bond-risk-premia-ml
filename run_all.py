"""End-to-end pipeline: data -> forecasts -> evaluation -> tables and figures.

Usage (from the repository root):
    python run_all.py                    # evaluation + report from stored forecasts (minutes)
    python run_all.py --forecast all     # re-estimate every model (about two hours on 2 CPUs)
    python run_all.py --forecast US_yields US_macro
    python run_all.py --data             # rebuild data/processed from the raw sources
    python run_all.py --download --data  # download raw data first
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

from brp import config as C  # noqa: E402
from brp import backtest as B  # noqa: E402
from brp import models as M  # noqa: E402

SPECS = {
    # --- replication of BBT (forward-rate levels as inputs), US Treasuries ---------------
    "US_yields": B.Spec("US_yields", "US", None, models=M.yields_models),
    "US_macro": B.Spec("US_macro", "US", "final", models=M.macro_models),
    # original design transferred to German Bunds
    "DE_yields": B.Spec("DE_yields", "DE", None, end=C.DE_END, models=M.yields_models),
    # --- look-ahead experiment: monthly re-estimation, correct vs leaky timing ------------
    "US_leak_correct": B.Spec("US_leak_correct", "US", None, "correct", 1, end=C.REPLICATION_END,
                              models=M.leak_models),
    "US_leak_leaky": B.Spec("US_leak_leaky", "US", None, "leaky", 1, end=C.REPLICATION_END, models=M.leak_models),
    "US_leakmacro_correct": B.Spec("US_leakmacro_correct", "US", "final", "correct", 1, end=C.REPLICATION_END,
                                   models=M.leak_macro_models),
    "US_leakmacro_leaky": B.Spec("US_leakmacro_leaky", "US", "final", "leaky", 1, end=C.REPLICATION_END,
                                 models=M.leak_macro_models),
    # --- stationary design (forward spreads) used for the extensions ---------------------
    "US_yields_spread": B.Spec("US_yields_spread", "US", None, models=M.yields_models, inputs="spread"),
    "US_macro_spread": B.Spec("US_macro_spread", "US", "final", models=M.macro_models, inputs="spread"),
    "DE_yields_spread": B.Spec("DE_yields_spread", "DE", None, end=C.DE_END, models=M.yields_models,
                               inputs="spread"),
    "DE_macro_spread": B.Spec("DE_macro_spread", "DE", "final", end=C.DE_END, models=M.macro_models,
                              inputs="spread"),
    # real-time FRED-MD vintages (one-month publication lag built into the vintages)
    "US_macro_rt_spread": B.Spec("US_macro_rt_spread", "US", "rt", start=C.RT_START, models=M.macro_models,
                                 inputs="spread"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="download raw data")
    ap.add_argument("--data", action="store_true", help="rebuild data/processed from data/raw")
    ap.add_argument("--forecast", nargs="*", default=None, help="spec names to re-estimate, or 'all'")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()

    if a.download or a.data:
        from brp import data as D
        if a.download:
            D.download_raw()
        D.build_processed()
    if a.forecast is not None:
        names = list(SPECS) if (not a.forecast or a.forecast == ["all"]) else a.forecast
        for n in names:
            B.save(B.run(SPECS[n]))
    if not a.no_report:
        from brp import paper, report
        report.build_all()
        if (C.ROOT / "paper" / "src" / "order.txt").exists():
            paper.render()
            paper.compile_pdf()


if __name__ == "__main__":
    main()
