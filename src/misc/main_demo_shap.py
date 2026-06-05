import numpy as np
import cvxpy as cp
import torch
from cvxpylayers.torch import CvxpyLayer
import shap
def create_cvxpy_layer(
        R_target: np.ndarray,
        R: np.ndarray,
        A: np.ndarray,
        b: np.ndarray
    ):
    n_dates, n_tickers = R.shape
    n_dates_, n_target_tickers = R_target.shape

    w = cp.Variable((n_tickers,), nonneg=True)
    betas_param = cp.Parameter((n_target_tickers,))
    objective = cp.sum_squares((R @ w - R_target @ betas_param))
    constraints = [
        cp.sum(w) == 1
    ]
    if A is not None:
        constraints.append(
            A @ w <= b
        )
    problem = cp.Problem(
        objective=cp.Minimize(objective),
        constraints=constraints
    )
    assert problem.is_dpp()
    cvxpylayer = CvxpyLayer(problem, parameters=[betas_param], variables=[w])
    return cvxpylayer


def main():
    rng = np.random.RandomState(123)
    n_targets = 3
    n = 10
    n_dates = 10

    betas = np.array([1.,1.,1.]) / 3.
    R_target = rng.randn(n_dates, n_targets)
    R = rng.randn(n_dates, n)

    A = np.array([
        [1.0, 0., 0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 0., 1., 0., 0., 0., 0., 0., 0.]
    ])
    b = np.array([0.1, 0.1])

    layer = create_cvxpy_layer(R_target, R, A, b)

    betas_tch = torch.tensor(betas, requires_grad=True)
    # solve the problem
    solution, = layer(betas_tch)

    print(", ".join([f"{wi:.2f}" for wi in solution.detach().numpy()]))
    # compute the gradient of the sum of the solution with respect to A, b
    # solution.sum().backward()

    explainer = shap.GradientExplainer(layer, data=[betas[None, :]])
    shap_values = explainer.shap_values(betas[None, :])
    print(shap_values)
    print('solution')
    print(solution)


if __name__ == '__main__':
    main()