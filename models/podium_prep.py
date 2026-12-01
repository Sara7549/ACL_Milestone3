import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

LOG_FEATS = ['drv_n_prior', 'tmraw_n_prior', 'tmlin_n_prior', 'drv_career_starts_prior', 'drv_circuit_starts_prior', 'drv_circuit_podiums_prior', 'ds_points_before', 'cs_points_before']

class Prep(BaseEstimator, TransformerMixin):
    def __init__(self, log=True, scale=True, indicators=True, order="impute_scale"):
        self.log, self.scale, self.indicators, self.order = log, scale, indicators, order

    def _log(self, X):
        X = X.copy()
        c = [c for c in LOG_FEATS if c in X.columns] if self.log else []
        if c:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_ = [c for c in X.columns if X[c].notna().any()]
        X = self._log(X[self.cols_])
        if self.order == "impute_scale":
            self.imp_ = SimpleImputer(strategy="median", add_indicator=self.indicators).fit(X)
            self.sc_ = StandardScaler().fit(self.imp_.transform(X)) if self.scale else None
        else:
            self.sc_ = StandardScaler().fit(X)
            self.imp_ = SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=self.indicators).fit(self.sc_.transform(X))
        flags = list(self.imp_.indicator_.features_) if self.indicators and self.imp_.indicator_ is not None else []
        self.names_ = self.cols_ + [f"{self.cols_[i]}__missing" for i in flags]
        return self

    def transform(self, X):
        X = self._log(pd.DataFrame(X)[self.cols_])
        if self.order == "impute_scale":
            Z = self.imp_.transform(X)
            return self.sc_.transform(Z) if self.sc_ is not None else Z
        return self.imp_.transform(self.sc_.transform(X))
