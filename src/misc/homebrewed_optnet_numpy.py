import numpy as np
import cvxpy as cp
from cvxpy import atoms


class ProblemInCanonicalForm:
    def __init__(self, Q, q, A, b, G, h):
        self.Q = Q  # n x n
        self.q = q  # n
        self.A = A  # ne x n
        self.b = b  # ne
        self.G = G  # ni x n
        self.h = h  # ni
        self.n, self.ne, self.ni = self._get_and_check_dimensions()

    def solve(self):
        z = cp.Variable((self.n))
        linear_equalities: cp.Constraint = self.A @ z == self.b
        linear_inequalities: cp.Constraint = self.G @ z <= self.h
        problem = cp.Problem(
            objective=cp.Minimize(atoms.quad_form(z, self.Q) + self.q @ z),
            constraints=[
                linear_equalities,
                linear_inequalities
            ]
        )
        problem.solve()
        z_star = z.value
        nu_star = linear_equalities.dual_value
        lambda_star = linear_inequalities.dual_value
        return z_star, nu_star, lambda_star

    def _get_and_check_dimensions(self):
        n, = {a.shape[-1] for a in self.Q, self.q, self.A, self.G if a is not None}
        ne_set = {a.shape[0] for a in self.A, self.b if a is not None}
        ne = 0
        if ne_set:
            ne, = ne_set
        ni_set = {a.shape[0] for a in self.G, self.h if a is not None}
        ni = 0
        if ni_set:
            ni, = ni_set
        return n, ne, ni

    def compute_gradients(self, z_star, nu_star, lambda_star, d_l_in_z_star):
        assert z_star.shape == (self.n,)
        assert nu_star.shape == (self.ne,)
        assert lambda_star.shape == (self.ni,)
        nl = d_l_in_z_star.shape[0]
        assert d_l_in_z_star.shape[1] == self.n

        D_lambda_star = np.diagflat(lambda_star)
        assert D_lambda_star.shape == (self.n, self.n) # (ni x ni)

        D_G_z_star_minus_h = np.diagflat(self.G @ z_star - self.h) # (ni x ni)
        assert D_lambda_star.shape == (self.ni, self.ni)
        # Eq. 7 OptNet paper

        X = [
            [self.Q, self.G.T @ D_lambda_star   , self.A.T                    ],  # (n x [n + ni + ne])
            [self.G, D_G_z_star_minus_h         , np.zeros((self.ni, self.ne))],  # (ni x [n + ni + ne])
            [self.A, np.zeros((self.n, self.ne)), np.zeros((self.n, self.ni)) ]   # (ne x [n + ni + ne])
        ]
        X = np.concatenate([np.concatenate(row, axis=1) for row in X], axis=0)

        Y = np.concatenate([
            d_l_in_z_star.T,                    # (n,       nl)
            np.zeros((self.ni + self.ne, nl))   # (ni + ne, nl)
        ], axis=0)  # ([n + ni + ne] x nl)

        dz_dlambda_dnu = - np.linalg.solve(a=X, b=Y)
        assert dz_dlambda_dnu.shape == (self.n + self.ni + self.ne,)
        d_z = dz_dlambda_dnu[:self.n]
        d_lambda = dz_dlambda_dnu[self.n: self.n + self.ni]
        d_nu = dz_dlambda_dnu[self.n + self.ni:]

        # Eq. 8 OptNet paper
        grad_Q = 0.5 * (np.outer(d_z, z_star) + np.outer(z_star, d_z))
        grad_q = d_z
        grad_A = np.outer(d_nu, z_star) + np.outer(nu_star, d_z)
        grad_b = -d_nu
        grad_G = D_lambda_star @ np.outer(d_nu, z_star) + np.outer(lambda_star, d_z)
        grad_h = - D_lambda_star @ d_lambda
        return grad_Q, grad_q, grad_A, grad_b, grad_G, grad_h

