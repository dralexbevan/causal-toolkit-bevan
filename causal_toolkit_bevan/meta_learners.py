"""Week 04: CATE estimation with meta-learners.

Each function takes ``(train, test, X, T, y)`` and returns a copy of ``test``
with one extra column, ``cate``.

- ``s_learner_discrete``  (binary treatment)
- ``t_learner_discrete``  (binary treatment)
- ``x_learner_discrete``  (binary treatment)
- ``double_ml_cate``      (continuous treatment)
"""

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict


def s_learner_discrete(train, test, X, T, y) -> pd.DataFrame:
    """S-Learner: a single model mu(X, T); CATE(x) = mu(x, 1) - mu(x, 0)."""
    model = LGBMRegressor(verbose=-1)
    model.fit(train[X + [T]], train[y])

    test_t1 = test[X].assign(**{T: 1})[X + [T]]
    test_t0 = test[X].assign(**{T: 0})[X + [T]]

    out = test.copy()
    out["cate"] = model.predict(test_t1) - model.predict(test_t0)
    return out


# ---
# ## 2. T-Learner (binary treatment)
# Fit **two** models: $\hat\mu_0$ on the controls ($T=0$) and $\hat\mu_1$ on the treated ($T=1$).
#
# $$\hat\tau(x)=\hat\mu_1(x)-\hat\mu_0(x)$$


def t_learner_discrete(train, test, X, T, y) -> pd.DataFrame:
    """T-Learner: mu0 fit on controls, mu1 fit on treated; CATE(x) = mu1(x) - mu0(x)."""
    train_t0 = train[train[T] == 0]
    train_t1 = train[train[T] == 1]

    m0 = LGBMRegressor(verbose=-1).fit(train_t0[X], train_t0[y])
    m1 = LGBMRegressor(verbose=-1).fit(train_t1[X], train_t1[y])

    out = test.copy()
    out["cate"] = m1.predict(test[X]) - m0.predict(test[X])
    return out


# ---
# ## 3. X-Learner (binary treatment)
# 1. **Stage 1:** fit $\hat\mu_0$ and $\hat\mu_1$, as in the T-learner.
# 2. **Stage 2:** impute effects, $\hat\tau_0(x_i)=\hat\mu_1(x_i)-y_i$ for controls and $\hat\tau_1(x_i)=y_i-\hat\mu_0(x_i)$ for treated, then fit a model to each.
# 3. **Combine** with the propensity score $e(x)$ from `LogisticRegression(penalty=None)`:
#
# $$\hat\tau(x)=e(x)\,\hat\tau_0(x)+(1-e(x))\,\hat\tau_1(x)$$


def x_learner_discrete(train, test, X, T, y) -> pd.DataFrame:
    """X-Learner.

    Stage 1: outcome models mu0 (controls) and mu1 (treated), as in the T-Learner.
    Stage 2: pseudo-effects tau0 = mu1(x) - y for controls, tau1 = y - mu0(x) for treated;
             fit a model for each.
    Final:   CATE(x) = e(x) * tau0(x) + (1 - e(x)) * tau1(x), with e(x) the propensity score.
    """
    train_t0 = train[train[T] == 0]
    train_t1 = train[train[T] == 1]

    # Propensity score model
    ps_model = LogisticRegression(penalty=None)
    ps_model.fit(train[X], train[T])

    # Stage 1
    m0 = LGBMRegressor(verbose=-1).fit(train_t0[X], train_t0[y])
    m1 = LGBMRegressor(verbose=-1).fit(train_t1[X], train_t1[y])

    # Stage 2: imputed treatment effects
    tau_hat_0 = m1.predict(train_t0[X]) - train_t0[y]
    tau_hat_1 = train_t1[y] - m0.predict(train_t1[X])

    m_tau_0 = LGBMRegressor(verbose=-1).fit(train_t0[X], tau_hat_0)
    m_tau_1 = LGBMRegressor(verbose=-1).fit(train_t1[X], tau_hat_1)

    # Combine, weighting by the propensity score
    ps_test = ps_model.predict_proba(test[X])[:, 1]

    out = test.copy()
    out["cate"] = ps_test * m_tau_0.predict(test[X]) + (1 - ps_test) * m_tau_1.predict(test[X])
    return out


# ---
# ## 4. Double ML (continuous treatment)
# 1. Partial out $X$ with **cross-fitting** (`cross_val_predict`, 5 folds): $\tilde T=T-\hat E[T|X]$ and $\tilde Y=Y-\hat E[Y|X]$.
# 2. Transformed outcome $Y^*=\tilde Y/\tilde T$, with weights $w=\tilde T^2$.
# 3. Fit the CATE model $\hat\tau(x)$ on $X$ with target $Y^*$ and sample weights $w$.


def double_ml_cate(train, test, X, T, y) -> pd.DataFrame:
    """Double ML (R-learner) for a continuous treatment.

    1. Cross-fit nuisance models: T_res = T - E[T|X], Y_res = Y - E[Y|X].
    2. Transformed outcome Y* = Y_res / T_res with weights w = T_res**2.
    3. Fit the CATE model tau(x) on X with Y* as target and w as sample weights.
    """
    debias_model = LGBMRegressor(verbose=-1)
    denoise_model = LGBMRegressor(verbose=-1)

    t_res = train[T] - cross_val_predict(debias_model, train[X], train[T], cv=5)
    y_res = train[y] - cross_val_predict(denoise_model, train[X], train[y], cv=5)

    y_star = y_res / t_res
    w = t_res ** 2

    cate_model = LGBMRegressor(verbose=-1)
    cate_model.fit(train[X], y_star, sample_weight=w)

    out = test.copy()
    out["cate"] = cate_model.predict(test[X])
    return out
