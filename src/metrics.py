import numpy as np


def shap_metric(shap_values, f, *args, **kwargs):
    metric_values = []
    for row in shap_values:
        metric_values.append(f(row, *args, **kwargs))
    return np.array(metric_values)


def calc_return(weights, R):
    return np.cumprod(R @ weights + 1)[-1] - 1


def calc_volatility(weights, R):
    return np.std(R @ weights)
