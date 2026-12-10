# Bond Risk Premia with Machine Learning: a leakage-free replication and extension

Capstone project, **AI for Finance** (Prof. Josep Gisbert). Author: **Agustin Diaz Vidriales**.
Project type: **B, replication** of Bianchi, Büchner & Tamoni (2021), *Bond Risk Premiums with
Machine Learning*, Review of Financial Studies 34(2), 1046-1089 (paper no. 67 of the course list).

The manuscript is in [`paper/main.pdf`](paper/main.pdf). Every table, figure and number in it is
produced by the code in this repository.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/agustindiazvidriales-cloud/bond-risk-premia-ml/blob/main/notebooks/reproduce.ipynb)

## What the project does

1. **Replication.** Re-implements the paper's full model set (PCA/PLS regressions, ridge, lasso,
   elastic net, gradient-boosted trees, random forests, extremely randomised trees, plain, hybrid
   and group-ensemble neural networks) to forecast one-year excess returns on 2- to 10-year US
   Treasury zero-coupon bonds, with forward rates alone and with 126 FRED-MD macro series.
2. **Look-ahead experiment.** Runs the same models with the original (leaky) timing and with a
   corrected timing that only uses returns already realised at the forecast date.
3. **Non-stationarity fix.** Replaces forward-rate levels with forward spreads.
4. **New contexts.** Post-publication period (2018-2025, incl. the 2022 bond crash), German Bunds
   (Bundesbank Svensson curve), and real-time FRED-MD vintages (1999-2026).
5. **Economic value.** Mean-variance duration timing with overlapping one-year cohorts: Sharpe
   ratio, maximum drawdown, turnover, certainty-equivalent gains and break-even transaction costs.

## Main findings

* **The published result does not replicate under correct timing.** Over 1989-2017, 12 of 12
  forward-rate models and 9 of 10 macro models have a negative out-of-sample R2; the best model
  (group-ensemble network) reaches 2.3% against 34.0% in the paper.
* **Look-ahead matters.** Switching to the original timing raises R2 by 14 percentage points on
  average and turns the group-ensemble network from -5.1% into 13.7%.
* **Stationary inputs restore modest predictability.** With forward spreads, macro-augmented extra trees and
  the group-ensemble network reach 16.4% and 8.0% (1989-2017), stay positive in 2018-2024
  (6.7% and 8.6%) and on German Bunds; real-time macro data cut R2 by about 5 points.
* **Economic value for long bonds, not short ones.** Timing the 10-year bond with the network raises the
  Sharpe ratio from 0.28 to 0.47 and adds 146 bp a year of certainty-equivalent return (break-even cost
  257 bp); there is no meaningful value at the 2-year maturity.

## Quick start

```bash
git clone https://github.com/agustindiazvidriales-cloud/bond-risk-premia-ml.git
cd bond-risk-premia-ml
pip install -r requirements.txt
python run_all.py                  # tables, figures, key numbers and the PDF from stored forecasts (~1 min)
python run_all.py --forecast all   # re-estimate every model in every specification (a few CPU-hours)
python run_all.py --download --data --no-report   # rebuild the data snapshot from the raw sources
```

On Google Colab, open the notebook with the badge above ([direct link](https://colab.research.google.com/github/agustindiazvidriales-cloud/bond-risk-premia-ml/blob/main/notebooks/reproduce.ipynb)) and choose
*Runtime > Run all*. Flags in the notebook choose between the fast path and a
full re-estimation from raw data.

## Repository layout

```
run_all.py                 single entry point (data -> forecasts -> evaluation -> tables/figures -> PDF)
src/brp/config.py          every design parameter (sample, split, embargo, grids, gamma, costs)
src/brp/data.py            downloads and builds yields, forward rates, excess returns, FRED-MD panels
src/brp/backtest.py        recursive out-of-sample engine with leakage-free timing
src/brp/models.py          linear, penalised and tree models; model sets of the paper
src/brp/nn.py              neural networks trained as batched ensembles (PyTorch)
src/brp/evaluation.py      R2_oos, Clark-West tests with Newey-West errors
src/brp/portfolio.py       duration-timing strategy, CER, Sharpe, drawdown, turnover, costs
src/brp/report.py          all tables and figures, plus results/key_numbers.json
src/brp/paper.py           renders paper/src/*.tex, filling every number from key_numbers.json
data/raw/                  raw files (Liu-Wu, Bundesbank, USREC, 2026 FRED-MD vintages; the 1999-2025
                           vintage archives, ~380 MB, are fetched by --download and not committed)
data/processed/            processed snapshot used by the pipeline (committed)
results/forecasts/         stored out-of-sample forecasts of every model and specification
results/tables/            CSV versions of every table
figures/                   figures (PDF and PNG)
paper/                     LaTeX sources, rendered main.tex, bibliography and main.pdf
notebooks/reproduce.ipynb  Colab notebook that runs the pipeline and displays the results
```

## Data sources (all public, no registration)

| Data | Source | Use |
|---|---|---|
| US zero-coupon yields, 1-360 months, 1961-2025 | Liu & Wu (2021), [Cynthia Wu's website](https://sites.google.com/view/jingcynthiawu/yield-data) | targets and predictors, US |
| Svensson parameters, listed Federal securities, 1972-2026 | [Deutsche Bundesbank](https://www.bundesbank.de) time-series API (BBSIS) | targets and predictors, Germany |
| FRED-MD, latest vintage and all vintages 1999-2026 | [St. Louis Fed, McCracken](https://www.stlouisfed.org/research/economists/mccracken/fred-databases) | macro predictors, revised and real-time |
| NBER recession indicator (USREC) | [FRED](https://fred.stlouisfed.org/series/USREC) | expansion/recession split |

`python run_all.py --download --data` re-downloads everything. Because FRED-MD and the yield curves
are revised over time, the committed snapshot in `data/processed/` is what guarantees that the
stored results reproduce exactly.

## Reproducibility notes

* All random seeds are fixed (network initialisations, tree ensembles); results are deterministic
  on a given machine. Neural networks can differ in the last decimals across CPU types.
* Models are re-estimated every January using only returns realised by that date; the look-ahead
  experiment re-estimates monthly.
* Run time of a full re-estimation: a few hours on 2-4 CPU cores (each specification takes 7-25
  minutes; the monthly look-ahead runs take longer), no GPU needed. The estimation checkpoints after
  every re-estimation date and resumes automatically if interrupted.
* The PDF is compiled only if `pdflatex` and `bibtex` are installed; otherwise `paper/main.tex` is
  written and can be compiled elsewhere (e.g. Overleaf, uploading `paper/` and `figures/`).

## Use of generative AI

Generative AI (Anthropic's Claude) was used as a coding and writing assistant, as declared in the
manuscript. The author is responsible for every component of the project.
