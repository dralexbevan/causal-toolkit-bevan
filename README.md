# causal-toolkit-bevan

[![Tests](https://github.com/dralexbevan/causal-toolkit-bevan/workflows/Tests/badge.svg)](https://github.com/dralexbevan/causal-toolkit-bevan/actions)
[![PyPI version](https://badge.fury.io/py/causal-toolkit-bevan.svg)](https://pypi.org/project/causal-toolkit-bevan/)

A Python package for causal inference methods: ATE estimation for randomized experiments, propensity score methods, and meta-learners for conditional average treatment effects (CATE).

Built for ADSP 32029 Causal Models in Data Science (University of Chicago), consolidating the Week 2–5 assignments.

## Installation

pip install causal-toolkit-bevan

```bash
# Clone the repository
git clone https://github.com/dralexbevan/causal-toolkit-bevan.git
cd causal-toolkit-bevan

# Install in editable mode with uv
uv pip install -e .

# Run tests to verify installation
uv run pytest
```

Or with plain pip: `pip install -e .` then `pytest`.

## Usage

```python
import numpy as np
import pandas as pd
from causal_toolkit_bevan import calculate_ate_ci, calculate_ate_pvalue, ipw, doubly_robust
from causal_toolkit_bevan import s_learner_discrete, t_learner_discrete, x_learner_discrete, double_ml_cate

# --- Randomized experiment (columns "T" and "Y") ---
rng = np.random.default_rng(42)
n = 1000
rct = pd.DataFrame({"T": rng.binomial(1, 0.5, n)})
rct["Y"] = np.where(rct["T"] == 1, rng.normal(10, 2, n), rng.normal(8, 2, n))

ate, ci_lower, ci_upper = calculate_ate_ci(rct)
ate, t_stat, p_value = calculate_ate_pvalue(rct)

# --- Observational data: propensity score methods ---
x = rng.normal(0, 1, n)
t = rng.binomial(1, 1 / (1 + np.exp(-x)))
obs = pd.DataFrame({"x": x, "t": t, "y": 2 * t + x + rng.normal(0, 1, n)})

ate_ipw = ipw(obs, "x", T="t", Y="y")
ate_dr = doubly_robust(obs, "x", T="t", Y="y")

# --- Meta-learners: CATE ---
train, test = obs.iloc[:800], obs.iloc[800:]
out = t_learner_discrete(train, test, ["x"], "t", "y")
out["cate"].head()
```

## API

### `rct` (Week 02): randomized experiments
Input data needs a binary treatment column `T` and an outcome column `Y`.

| Function | Returns | Description |
|---|---|---|
| `calculate_ate_ci(data, alpha=0.05)` | `(ate, ci_lower, ci_upper)` | Difference-in-means ATE with a normal-approximation (1 − α) confidence interval |
| `calculate_ate_pvalue(data)` | `(ate, t_stat, p_value)` | ATE with t-statistic and two-sided p-value for H₀: ATE = 0 |

### `propensity` (Week 03): propensity score methods
`formula` is a patsy right-hand-side formula for the covariates (e.g. `"x1 + x2 + C(group)"`).

| Function | Returns | Description |
|---|---|---|
| `ipw(df, ps_formula, T, Y)` | `float` | ATE by inverse propensity weighting (logistic propensity model) |
| `doubly_robust(df, formula, T, Y)` | `float` | Doubly robust (AIPW) ATE combining a logistic propensity model with linear outcome models |

### `meta_learners` (Week 04): CATE estimation
All take `(train, test, X, T, y)`, where `X` is a list of covariate column names, and return a copy of `test` with an added `cate` column. Base models are LightGBM regressors.

| Function | Treatment | Description |
|---|---|---|
| `s_learner_discrete` | binary | One model μ(X, T); CATE = μ(x, 1) − μ(x, 0) |
| `t_learner_discrete` | binary | Separate models for treated and control; CATE = μ₁(x) − μ₀(x) |
| `x_learner_discrete` | binary | Imputed effects per arm, combined with propensity weights |
| `double_ml_cate` | continuous | Double ML / R-learner with 5-fold cross-fitted nuisance models |

## Tests (Week 05)

`tests/test_meta_learners.py` checks each learner's output (DataFrame shape, `cate` column, numeric, no NaNs) and its accuracy on simulated data with known treatment effects.

```bash
uv run pytest tests/ -v
```

## License

MIT
