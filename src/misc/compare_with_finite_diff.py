import cvxpy as cp
import numpy as np


def get_problem_nd(n, q, p):
    x = cp.Variable((n,))
    problem = cp.Problem(
        cp.Minimize(cp.square((q * cp.sum(x) - 2 * p))),
        [x >= 0]
    )
    return problem, x


def problem_solution(get_problem, n, q, p):
    problem, x = get_problem(n, q, p)
    problem.solve()
    return x.value


def df_dp(get_problem, n, q, p):
    h = 1e-12
    grad_q = (problem_solution(get_problem, n, q + h, p) - problem_solution(get_problem, n, q, p)) / h
    grad_p = (problem_solution(get_problem, n, q, p + h) - problem_solution(get_problem, n, q, p)) / h
    return grad_q, grad_p


def main():
    p = cp.Parameter()
    q = cp.Parameter()

    for n in range(3, 5):
        print(80 * '=')
        print(f"get_problem_{n}d")
        problem, x = get_problem_nd(n, q, p)

        q.value = 1.0
        p.value = 3.0
        problem.solve(requires_grad=True, eps=1e-10)

        dS = np.empty((2, n))
        dparam = 1e-3
        for i, param in enumerate((q, p)):
            param.delta = dparam
            problem.derivative()
            dS[i] = x.delta / dparam
            param.delta = 0

        print(f"x.value {x.value}")
        problem.backward()
        print(f"FINITE DIF {df_dp(get_problem_nd, n, q.value, p.value)}")
        print(f"GRAD WITH BACKWARD {q.gradient=}\t{p.gradient=}")
        print(f"GRAD WITH DERIVATIVE\n{dS}")


if __name__ == '__main__':
    main()

