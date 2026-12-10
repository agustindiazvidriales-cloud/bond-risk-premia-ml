"""Forecasting models (Bianchi, Buchner & Tamoni, 2021, Section 3.2).

Every model receives inputs that were standardised with statistics of the
data it is trained on, and targets standardised the same way. Models that
need hyperparameters (`needs_validation = True`) are fitted on the training
block and tuned on the validation block; the others use the full in-sample
block, as in the paper.

Interface: fit(Xtr, Ytr, Xva, Yva, meta) -> self ; predict(X) -> (n, 6)
meta = {"fwd_idx": [...], "macro_idx": [...], "groups": [...], "seed": int}
"""
from __future__ import annotations

import os
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

from .nn import NNEnsemble

warnings.filterwarnings("ignore", category=ConvergenceWarning)
N_JOBS = int(os.environ.get("BRP_THREADS", "2"))


def _mse(a, b):
    return float(np.mean((a - b) ** 2))


# ----------------------------------------------------------------------------
# Linear models without tuning
# ----------------------------------------------------------------------------
class OLS:
    """Cochrane-Piazzesi regression on the short rate and nine forwards."""

    needs_validation = False

    def __init__(self, name="OLS (CP)"):
        self.name = name

    def fit(self, X, Y, *_):
        self.m = LinearRegression().fit(X, Y)
        return self

    def predict(self, X):
        return self.m.predict(X)


class PCR:
    needs_validation = False

    def __init__(self, k, name=None, cols="all"):
        self.k, self.cols, self.name = k, cols, name or f"PCR-{k}"

    def fit(self, X, Y, Xva, Yva, meta):
        self.idx = meta["fwd_idx"] if self.cols == "fwd" else list(range(X.shape[1]))
        self.pca = PCA(self.k).fit(X[:, self.idx])
        self.m = LinearRegression().fit(self.pca.transform(X[:, self.idx]), Y)
        return self

    def predict(self, X):
        return self.m.predict(self.pca.transform(X[:, self.idx]))


class LudvigsonNg:
    """First eight principal components of the macro panel plus the CP factor."""

    needs_validation = False

    def __init__(self, name="PCA-8 + CP (LN)"):
        self.name = name

    def fit(self, X, Y, Xva, Yva, meta):
        self.f, self.mac = meta["fwd_idx"], meta["macro_idx"]
        self.cp = LinearRegression().fit(X[:, self.f], Y.mean(1))
        self.pca = PCA(8).fit(X[:, self.mac])
        self.m = LinearRegression().fit(self._z(X), Y)
        return self

    def _z(self, X):
        return np.column_stack([self.pca.transform(X[:, self.mac]), self.cp.predict(X[:, self.f])])

    def predict(self, X):
        return self.m.predict(self._z(X))


class PLS:
    needs_validation = False

    def __init__(self, k, name=None):
        self.k, self.name = k, name or f"PLS-{k}"

    def fit(self, X, Y, *_):
        self.ms = [PLSRegression(self.k, scale=False).fit(X, Y[:, j]) for j in range(Y.shape[1])]
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X).ravel() for m in self.ms])


# ----------------------------------------------------------------------------
# Penalised regressions (one model per maturity, penalty tuned on validation)
# ----------------------------------------------------------------------------
class Penalised:
    needs_validation = True

    def __init__(self, kind, name):
        self.kind, self.name = kind, name
        self.grid = {
            "ridge": np.logspace(-1, 4, 11),
            "lasso": np.logspace(-3, 0, 10),
            "enet": np.logspace(-3, 0, 10),
        }[kind]

    def _est(self, a):
        if self.kind == "ridge":
            return Ridge(alpha=a)
        if self.kind == "lasso":
            return Lasso(alpha=a, max_iter=20000)
        return ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000)

    def fit(self, X, Y, Xva, Yva, meta):
        self.ms, self.alpha_ = [], []
        for j in range(Y.shape[1]):
            fits = [self._est(a).fit(X, Y[:, j]) for a in self.grid]
            k = int(np.argmin([_mse(m.predict(Xva), Yva[:, j]) for m in fits]))
            self.ms.append(fits[k])
            self.alpha_.append(self.grid[k])
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.ms])


# ----------------------------------------------------------------------------
# Regression trees
# ----------------------------------------------------------------------------
class Forest:
    """Random forest or extremely randomised trees (multi-output trees)."""

    needs_validation = True

    def __init__(self, kind, name, n_estimators=300, depths=(3, 6, None), min_leaf=5):
        self.kind, self.name, self.n = kind, name, n_estimators
        self.depths, self.min_leaf = depths, min_leaf
        self.importance_ = None

    def fit(self, X, Y, Xva, Yva, meta):
        Est = RandomForestRegressor if self.kind == "rf" else ExtraTreesRegressor
        best = (np.inf, None)
        for depth in self.depths:
            for mf in (0.33, 1.0):
                m = Est(n_estimators=self.n, max_depth=depth, max_features=mf, min_samples_leaf=self.min_leaf,
                        n_jobs=N_JOBS, random_state=meta.get("seed", 0)).fit(X, Y)
                s = _mse(m.predict(Xva), Yva)
                if s < best[0]:
                    best = (s, m)
        self.m = best[1]
        self.importance_ = self.m.feature_importances_
        return self

    def predict(self, X):
        return self.m.predict(X)


class GBRT:
    """Gradient boosted trees, one per maturity; depth and number of trees tuned on validation."""

    needs_validation = True

    def __init__(self, name="GBRT", max_trees=300):
        self.name, self.max_trees = name, max_trees

    def fit(self, X, Y, Xva, Yva, meta):
        self.ms = []
        for j in range(Y.shape[1]):
            best = (np.inf, None, None)
            for depth in (1, 2, 3):
                m = GradientBoostingRegressor(n_estimators=self.max_trees, learning_rate=0.05, max_depth=depth,
                                              subsample=0.8, min_samples_leaf=5,
                                              random_state=meta.get("seed", 0)).fit(X, Y[:, j])
                errs = [_mse(p, Yva[:, j]) for p in m.staged_predict(Xva)]
                k = int(np.argmin(errs))
                if errs[k] < best[0]:
                    best = (errs[k], m, k + 1)
            self.ms.append((best[1], best[2]))
        return self

    def predict(self, X):
        out = []
        for m, k in self.ms:
            for i, p in enumerate(m.staged_predict(X), start=1):
                if i == k:
                    out.append(p)
                    break
        return np.column_stack(out)


# ----------------------------------------------------------------------------
# Model sets used in the paper's two applications
# ----------------------------------------------------------------------------
def yields_models():
    return [
        OLS("OLS (CP)"),
        PCR(3, "PCR-3"),
        PLS(3, "PLS-3"),
        Penalised("ridge", "Ridge"),
        Penalised("lasso", "Lasso"),
        Penalised("enet", "Elastic net"),
        GBRT("GBRT"),
        Forest("rf", "Random forest"),
        Forest("et", "Extra trees"),
        NNEnsemble("NN-1 (3)", "mlp", [3]),
        NNEnsemble("NN-2 (7,7)", "mlp", [7, 7]),
        NNEnsemble("NN-3 (7,7,7)", "mlp", [7, 7, 7]),
    ]


def macro_models():
    return [
        LudvigsonNg("PCA-8 + CP (LN)"),
        PLS(8, "PLS-8"),
        Penalised("ridge", "Ridge"),
        Penalised("lasso", "Lasso"),
        Penalised("enet", "Elastic net"),
        GBRT("GBRT"),
        Forest("rf", "Random forest"),
        Forest("et", "Extra trees"),
        NNEnsemble("NN hybrid-3 (32,16,8)", "hybrid", [32, 16, 8]),
        NNEnsemble("NN group-ensemble", "group", [1]),
    ]


def leak_models():
    """Forward-rate models used in the look-ahead experiment (monthly re-estimation)."""
    return [
        OLS("OLS (CP)"),
        PCR(3, "PCR-3"),
        Forest("et", "Extra trees", n_estimators=150),
        NNEnsemble("NN-1 (3)", "mlp", [3]),
    ]


def leak_macro_models():
    """Macro models used in the look-ahead experiment (monthly re-estimation)."""
    return [
        LudvigsonNg("PCA-8 + CP (LN)"),
        Forest("et", "Extra trees", n_estimators=150),
        NNEnsemble("NN group-ensemble", "group", [1]),
    ]
