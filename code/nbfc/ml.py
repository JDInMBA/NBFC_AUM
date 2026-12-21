"""Global machine-learning models trained across many lenders.

GBM-A / MLP-A   : direct multi-horizon models of log(A_{T+h}/A_T) (one model per h).
GBM-AK          : GBM-A plus kernel features (carry ratios and kernel-scaled turnover).
GBM-D           : global model of future disbursal, log(D_{T+i}) - log(mean D_{T-3..T}),
                  pooled over i = 1..4; its forecast feeds the kernel (two-stage model).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GBM_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  verbose=-1, n_jobs=1)


def _gbm(seed, objective="regression", alpha=None):
    import lightgbm as lgb
    kw = dict(GBM_PARAMS, random_state=seed, objective=objective)
    if alpha is not None:
        kw["alpha"] = alpha
    return lgb.LGBMRegressor(**kw)


def _mlp(seed):
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=800,
                                      early_stopping=True, random_state=seed))


class GlobalModel:
    """One regressor per key (e.g. horizon), fitted on a long table of feature dicts."""

    def __init__(self, kind="gbm", seed=0, drop=()):
        self.kind, self.seed, self.drop = kind, seed, tuple(drop)
        self.models, self.cols = {}, {}

    def _X(self, df, key):
        X = df[self.cols[key]].copy()
        if "fq" in X:
            X["fq"] = X["fq"].astype(float)
        return X.to_numpy(float)

    def fit(self, rows: pd.DataFrame, key_col: str, target: str):
        for key, g in rows.groupby(key_col):
            cols = [c for c in g.columns if c not in (key_col, target, "lender", "T", "set")
                    and not c.startswith("_") and c not in self.drop and g[c].notna().all()]
            self.cols[key] = cols
            m = _gbm(self.seed) if self.kind == "gbm" else _mlp(self.seed)
            m.fit(self._X(g, key), g[target].to_numpy(float))
            self.models[key] = m
        return self

    def predict(self, rows: pd.DataFrame, key_col: str):
        out = np.full(len(rows), np.nan)
        for key, idx in rows.groupby(key_col).groups.items():
            g = rows.loc[idx]
            out[rows.index.get_indexer(idx)] = self.models[key].predict(self._X(g, key))
        return out
