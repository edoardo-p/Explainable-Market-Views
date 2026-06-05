import cvxpy as cp
import numpy as np


def demo_problem(
        betas: np.ndarray,
        R_target: np.ndarray,
        R: np.ndarray,
        A: np.ndarray,
        b: np.ndarray
    ):
    # TODO center R and R_target in 0
    n_dates, n_tickers = R.shape
    n_dates_, n_target_tickers = R_target.shape

    w = cp.Variable((n_tickers,), nonneg=True)
    betas_param = cp.Parameter(betas.shape)
    betas_param.value = betas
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
    problem.solve(requires_grad=True)
    problem.backward()
    return objective.value, w.value, betas_param.gradient


def main():
    rng = np.random.RandomState(123)
    n_targets = 3
    n = 10
    n_dates = 10

    betas = np.array([1.,1.,1.]) / 3.
    R_target = rng.randn(n_dates, n_targets)
    R = rng.randn(n_dates, n)
    objective, w, betas_gradient = demo_problem(
        betas=betas,
        R_target=R_target,
        R=R,
        A=np.array([
            [1.0, 0., 0., 0., 0., 0., 0., 0., 0., 0.],
            [0., 0., 0., 1., 0., 0., 0., 0., 0., 0.]
        ]),
        b=np.array([0.1, 0.1])
    )
    print('objective')
    print(objective)
    print('w')
    print(", ".join([f"{wi:.4f}" for wi in w]))
    print('betas_gradient')
    print(betas_gradient)


if __name__ == '__main__':
    main()