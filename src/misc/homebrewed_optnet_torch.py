import sys
import traceback

import numpy as np
import cvxpy as cp
from cvxpy import atoms
import torch
from torch.autograd import Function
from torch.autograd import gradcheck

# TODO fare versione batched


def solve(Q, q, A, b, G, h):
    n, ne, ni = get_and_check_dimensions(Q, q, A, b, G, h)

    z = cp.Variable((n,))

    constraints = []

    if ne != 0:
        linear_equalities: cp.Constraint = A @ z == b
        constraints.append(linear_equalities)
    if ni != 0:
        linear_inequalities: cp.Constraint = G @ z <= h
        constraints.append(linear_inequalities)

    objective = atoms.quad_form(z, Q)
    if q is not None:
        objective = objective + q @ z
    problem = cp.Problem(
        objective=cp.Minimize(objective),
        constraints=constraints
    )
    problem.solve()
    z_star = z.value
    nu_star = np.zeros((0,))
    if ne != 0:
        nu_star = linear_equalities.dual_value
    lambda_star = np.zeros((0,))
    if ni != 0:
        lambda_star = linear_inequalities.dual_value
    return z_star, nu_star, lambda_star


def get_and_check_dimensions(Q, q, A, b, G, h):
    n, = {a.shape[-1] for a in (Q, q, A, G) if a is not None}
    ne_set = {a.shape[0] for a in (A, b) if a is not None}
    ne = 0
    if ne_set:
        ne, = ne_set
    ni_set = {a.shape[0] for a in (G, h) if a is not None}
    ni = 0
    if ni_set:
        ni, = ni_set
    return n, ne, ni


# @torch.autograd.function.once_differentiable
class QuadraticProblemFunction(Function):
    @staticmethod
    def forward(ctx, Q, q, A, b, G, h):
        assert Q is not None
        assert (A is None and b is None) or (A is not None and b is not None)
        assert (G is None and h is None) or (G is not None and h is not None)

        args = tuple(m.detach().numpy() if m is not None else None for m in (Q, q, A, b, G, h))
        z_star, nu_star, lambda_star = solve(*args)
        z_star, nu_star, lambda_star = torch.tensor(z_star), torch.tensor(nu_star), torch.tensor(lambda_star)
        ctx.save_for_backward(Q, q, A, b, G, h, z_star, nu_star, lambda_star)
        return z_star

    @staticmethod
    def backward(ctx, dl_in_dz_star):
        Q, _q, A, _b, G, h, z_star, nu_star, lambda_star = [v.detach().numpy() for v in ctx.saved_tensors]

        n, ne, ni, nl = [s.shape[0] for s in (z_star, nu_star, lambda_star, dl_in_dz_star)]

        if A is None:
            A = np.zeros((ne, n))

        if G is None:
            G = np.zeros((ni, n))  # ni x n
            h = np.zeros((ni,))  # ni

        assert dl_in_dz_star.shape[0] == n

        D_lambda_star = np.diagflat(lambda_star)
        assert D_lambda_star.shape == (ni, ni) # (ni x ni)

        D_G_z_star_minus_h = np.diagflat(G @ z_star - h) # (ni x ni)
        assert D_G_z_star_minus_h.shape == (ni, ni)

        # Eq. 7 OptNet paper
        X = [
            [Q, G.T @ D_lambda_star, A.T               ],  # (n x [n + ni + ne])
            [G, D_G_z_star_minus_h , np.zeros((ni, ne))],  # (ni x [n + ni + ne])
            [A, np.zeros((ne, n))  , np.zeros((ne, ne))]   # (ne x [n + ni + ne])
        ] # ([n + ni + ne] x [n + ni + ne])
        X = np.concatenate([np.concatenate(row, axis=1) for row in X], axis=0)

        y = np.concatenate([
            dl_in_dz_star.T,          # (n,       nl)
            np.zeros((ni + ne))   # (ni + ne, nl)
        ], axis=0)  # ([n + ni + ne] x nl)

        dz_dlambda_dnu = - np.linalg.solve(a=X, b=y)
        assert dz_dlambda_dnu.shape == (n + ni + ne,)
        d_z = dz_dlambda_dnu[:n]
        d_lambda = dz_dlambda_dnu[n: n + ni]
        d_nu = dz_dlambda_dnu[n + ni:]

        # Eq. 8 OptNet paper
        grad_Q = 0.5 * (np.outer(d_z, z_star) + np.outer(z_star, d_z))
        grad_q = d_z
        grad_A = np.outer(d_nu, z_star) + np.outer(nu_star, d_z)
        grad_b = -d_nu
        grad_G = D_lambda_star @ np.outer(d_lambda, z_star) + np.outer(lambda_star, d_z)
        grad_h = - D_lambda_star @ d_lambda
        grad_Q, grad_q, grad_A, grad_b, grad_G, grad_h = map(torch.tensor, [grad_Q, grad_q, grad_A, grad_b, grad_G, grad_h])
        return grad_Q, grad_q, grad_A, grad_b, grad_G, grad_h


quadratic_problem = QuadraticProblemFunction.apply


def generate_random_problem(Q_grad_flag):
    rng = np.random.RandomState(123)
    n = 3
    n_dates = 10
    R_value = rng.randn(n_dates, n)
    R_value = R_value - R_value.mean(axis=0)[None, :]

    cov = R_value.T @ R_value
    Q = torch.tensor(cov, requires_grad=Q_grad_flag)
    q = torch.tensor(np.zeros((n,)))
    A = torch.tensor(np.ones((1, n)), requires_grad=True)
    b = torch.tensor(np.ones((1,)), requires_grad=True)
    G = torch.tensor(-np.eye(n), requires_grad=True)
    h = torch.tensor(np.zeros((n,)), requires_grad=True)
    return Q, q,  A,  b,  G,  h


def main():
    for Q_grad_flag in [True, False]:
        print('=' * 80)
        print(("Compute" if Q_grad_flag else "Do not compute") + " the gradient w.r.t. Q")
        sys.stdout.flush()
        Q, q,  A,  b,  G,  h = generate_random_problem(Q_grad_flag=Q_grad_flag)
        try:
            test = gradcheck(quadratic_problem, (Q, q, A, b, G, h), eps=1e-8, atol=1e-4)
            print(test)
        except:
            traceback.print_exc()
        sys.stderr.flush()


if __name__ == '__main__':
    main()

# TOY PROBLEM WITH ANALYTICAL SOLUTION AND DERIVATIVE
# min z' Sigma z
# sum(z) = 1
#
# L(z, lambda) = 1 /2 * z' Sigma z - lambda (sum(z) - 1)
#
# d L / d z = Sigma z - lambda 1 = 0
# d L / d lambda = - sum(z) + 1 = 0

# z = lambda * Sigma^-1 @ 1
# lambda = 1 / sum(1' Sigma^-1 @ 1)
# z_star = Sigma^-1 @ 1 / sum(1' Sigma^-1 @ 1)
# z_star = Sigma^-1 @ 1 / sum(1' Sigma^-1 @ 1)


