"""Week 03: propensity score methods (IPW and doubly robust ATE)."""

import numpy as np
import pandas as pd
import patsy
from sklearn.linear_model import LogisticRegression, LinearRegression


def ipw(df: pd.DataFrame, ps_formula: str, T: str, Y: str) -> float:
    """Average Treatment Effect via Inverse Propensity Weighting."""
    X = patsy.dmatrix(ps_formula, df)
    t = df[T].values
    y = df[Y].values

    ps_model = LogisticRegression(penalty=None, max_iter=1000).fit(X, t)
    ps = ps_model.predict_proba(X)[:, 1]

    return float(np.mean((t - ps) / (ps * (1 - ps)) * y))


def doubly_robust(df: pd.DataFrame, formula: str, T: str, Y: str) -> float:
    """Average Treatment Effect via the Doubly Robust estimator."""
    X = patsy.dmatrix(formula, df)
    t = df[T].values
    y = df[Y].values

    # Propensity score model
    ps_model = LogisticRegression(penalty=None, max_iter=1000).fit(X, t)
    ps = ps_model.predict_proba(X)[:, 1]

    # Outcome models, fit within each group, predicted for everyone
    mu0 = LinearRegression().fit(X[t == 0], y[t == 0]).predict(X)
    mu1 = LinearRegression().fit(X[t == 1], y[t == 1]).predict(X)

    return float(
        np.mean(t * (y - mu1) / ps + mu1)
        - np.mean((1 - t) * (y - mu0) / (1 - ps) + mu0)
    )
