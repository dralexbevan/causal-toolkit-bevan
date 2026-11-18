"""Week 02: ATE estimation from randomized controlled trial (RCT) data.

Formulae
--------
- ATE = E[Y|T=1] - E[Y|T=0]
- SE(ATE) = sqrt(Var(Y|T=1)/n1 + Var(Y|T=0)/n0)
- CI = ATE +/- z_(alpha/2) * SE
- t = ATE / SE,  p = 2 * (1 - Phi(|t|))

The input DataFrame must have a binary treatment column ``T`` and an
outcome column ``Y``.
"""

from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats


def _ate_and_se(data: pd.DataFrame) -> Tuple[float, float]:
    """Difference-in-means ATE and its (unpooled) standard error."""
    y1 = data.loc[data["T"] == 1, "Y"]  # outcomes, treated group
    y0 = data.loc[data["T"] == 0, "Y"]  # outcomes, control group
    ate = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return float(ate), float(se)


def calculate_ate_ci(
    data: pd.DataFrame, alpha: float = 0.05
) -> Tuple[float, float, float]:
    """ATE with a (1 - alpha) normal-approximation confidence interval.

    Returns
    -------
    (ate, ci_lower, ci_upper)
    """
    ate, se = _ate_and_se(data)
    z = stats.norm.ppf(1 - alpha / 2)
    return ate, float(ate - z * se), float(ate + z * se)


def calculate_ate_pvalue(data: pd.DataFrame) -> Tuple[float, float, float]:
    """ATE with the t-statistic and two-sided p-value for H0: ATE = 0.

    Returns
    -------
    (ate, t_stat, p_value)
    """
    ate, se = _ate_and_se(data)
    t_stat = ate / se
    p_value = 2 * (1 - stats.norm.cdf(abs(t_stat)))
    return ate, float(t_stat), float(p_value)
