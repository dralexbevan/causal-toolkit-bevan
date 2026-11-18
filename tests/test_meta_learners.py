"""Week 05: pytest tests for the meta-learners."""
import numpy as np
import pandas as pd

#These are the functions from last week that we will test here
from causal_toolkit_bevan import (
    s_learner_discrete,
    t_learner_discrete,
    x_learner_discrete,
    double_ml_cate,
)

X = ["x1", "x2"] #Two covariates
T = "t" #Treatment
Y = "y" #Outcome


# Test data generation 
def simple_data():
    
    np.random.seed(42)
    n = 1000

    # Covariates
    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    # Treatment assignment (confounded)
    prob_t = 1 / (1 + np.exp(-(0.5 * x1 + 0.3 * x2)))
    t = np.random.binomial(1, prob_t, n)

    # Outcome with constant treatment effect = 2.0
    y = 2.0 * t + x1 + 0.5 * x2 + np.random.normal(0, 0.5, n)

    df = pd.DataFrame({'x1': x1, 'x2': x2, 't': t, 'y': y})

    # Split into train/test
    train = df.iloc[:800].copy()
    test = df.iloc[800:].copy()

    return train, test

 #This is for continuuous treatment data 
def continuous_treatment_data():
    
    np.random.seed(789)
    n = 1000

    # Covariates
    x1 = np.random.normal(0, 1, n)
    x2 = np.random.normal(0, 1, n)

    # Continuous treatment
    t = 10 + x1 + 2*x2 + np.random.normal(0, 1, n)

    # Outcome: linear effect of treatment
    y = t + x1 + 0.5*x2 + np.random.normal(0, 0.5, n)

    df = pd.DataFrame({'x1': x1, 'x2': x2, 't': t, 'y': y})

    train = df.iloc[:800].copy()
    test = df.iloc[800:].copy()

    return train, test


# S-learner Test

#Make a dataframe with constant treatment effect 
def test_s_learner_returns_dataframe():
    train, test = simple_data()
    result = s_learner_discrete(train, test, X, T, Y)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(test)

#Does the S Learner have a column called CATE?
def test_s_learner_has_cate_column():
    train, test = simple_data()
    result = s_learner_discrete(train, test, X, T, Y)
    assert 'cate' in result.columns

#This tests the answer for CATE and wants it to be within 0.6 of 2.0.
def test_s_learner_constant_effect():
    train, test = simple_data()
    result = s_learner_discrete(train, test, X, T, Y)
    true_effect = 2.0
    tolerance = 0.6       
    estimated_ate = result['cate'].mean()
    assert abs(estimated_ate - true_effect) < tolerance

#No strings or objects in the CATE column, only numeric values
def test_s_learner_return_numeric_cate():
    train, test = simple_data()
    result = s_learner_discrete(train, test, X, T, Y)
    assert pd.api.types.is_numeric_dtype(result['cate'])

#No NaN values in the CATE column
def test_s_learner_no_nan_values():
    train, test = simple_data()
    result = s_learner_discrete(train, test, X, T, Y)
    assert not result['cate'].isna().any()



# T-learner, X-learner Tests

#Returns a dataframe with the same length as the test set
def test_t_learner_returns_dataframe():
    train, test = simple_data()
    result = t_learner_discrete(train, test, X, T, Y)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(test)

#Does the T Learner have a column called CATE?
def test_t_learner_has_cate_column():
    train, test = simple_data()
    result = t_learner_discrete(train, test, X, T, Y)
    assert 'cate' in result.columns

#This tests the answer for CATE and wants it to be within 0.6 of 2.0.
def test_t_learner_constant_effect():
    train, test = simple_data()
    result = t_learner_discrete(train, test, X, T, Y)
    true_effect = 2.0
    tolerance = 0.6
    estimated_ate = result['cate'].mean()
    assert abs(estimated_ate - true_effect) < tolerance

#No strings or objects in the CATE column, only numeric values
def test_t_learner_return_numeric_cate():
    train, test = simple_data()
    result = t_learner_discrete(train, test, X, T, Y)
    assert pd.api.types.is_numeric_dtype(result['cate'])

#No NaN values in the CATE column
def test_t_learner_no_nan_values():
    train, test = simple_data()
    result = t_learner_discrete(train, test, X, T, Y)
    assert not result['cate'].isna().any()

#Returns a dataframe for the X learner with the same length as the test set
def test_x_learner_returns_dataframe():
    train, test = simple_data()
    result = x_learner_discrete(train, test, X, T, Y)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(test)

#Does the X Learner have a column called CATE?
def test_x_learner_has_cate_column():
    train, test = simple_data()
    result = x_learner_discrete(train, test, X, T, Y)
    assert 'cate' in result.columns

#This tests the answer for CATE and wants it to be within 0.6 of 2.0.
def test_x_learner_constant_effect():
    train, test = simple_data()
    result = x_learner_discrete(train, test, X, T, Y)
    true_effect = 2.0
    tolerance = 0.6
    estimated_ate = result['cate'].mean()
    assert abs(estimated_ate - true_effect) < tolerance

#No strings or objects in the CATE column, only numeric values
def test_x_learner_return_numeric_cate():
    train, test = simple_data()
    result = x_learner_discrete(train, test, X, T, Y)
    assert pd.api.types.is_numeric_dtype(result['cate'])

#No NaN values in the CATE column
def test_x_learner_no_nan_values():
    train, test = simple_data()
    result = x_learner_discrete(train, test, X, T, Y)
    assert not result['cate'].isna().any()



# Double ML


def test_double_ml_returns_dataframe():
    train, test = simple_data()
    result = double_ml_cate(train, test, X, T, Y)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(test)

#Does Double ML have a column called CATE?
def test_double_ml_has_cate_column():
    train, test = simple_data()
    result = double_ml_cate(train, test, X, T, Y)
    assert 'cate' in result.columns

#This tests the answer for CATE and wants it to be within 0.6 of 2.0.
def test_double_ml_constant_effect():
    train, test = simple_data()
    result = double_ml_cate(train, test, X, T, Y)
    true_effect = 2.0
    tolerance = 0.6
    estimated_ate = result['cate'].mean()
    assert abs(estimated_ate - true_effect) < tolerance

#No strings or objects in the CATE column, only numeric values
def test_double_ml_return_numeric_cate():
    train, test = simple_data()
    result = double_ml_cate(train, test, X, T, Y)
    assert pd.api.types.is_numeric_dtype(result['cate'])

#No NaN values in the CATE column
def test_double_ml_no_nan_values():
    train, test = simple_data()
    result = double_ml_cate(train, test, X, T, Y)
    assert not result['cate'].isna().any()

#Ensures that the treatment is continuous and that the CATE column is numeric and has no NaN values. It also checks that the mean of the CATE column is within 0.5 of the true effect of 1.0.
def test_double_ml_continuous_treatment():
    train, test = continuous_treatment_data()
    result = double_ml_cate(train, test, X, T, Y)
    assert isinstance(result, pd.DataFrame)
    assert 'cate' in result.columns
    assert len(result) == len(test)
    assert pd.api.types.is_numeric_dtype(result['cate'])
    assert not result['cate'].isna().any()
    # true effect of t on y is 1.0
    assert abs(result['cate'].mean() - 1.0) < 0.5
