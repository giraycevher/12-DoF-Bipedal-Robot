"""
qp_solver.py
============
A small solver (numpy + scipy only) for dense convex
quadratic programs of the form

    minimize    1/2 x^T P x + q^T x
    subject to  l <= A x <= u

Equality constraints are rows with l == u; one-sided constraints use
l = -inf or u = +inf.

Method: ADMM (Alternating Direction Method of Multipliers), the same
splitting used by the OSQP solver (Stellato et al., 2020). We introduce
z = A x and alternate between three cheap steps:

    1. x-step: solve a linear system with the fixed matrix
           K = P + sigma*I + A^T diag(rho) A
       (factorized once with Cholesky, so each iteration is two
       triangular solves),
    2. z-step: project onto the box [l, u] (just np.clip),
    3. y-step: update the Lagrange multipliers.

Why not a library? The whole-body controller (controllers/wbc.py) solves
one ~40-variable QP per millisecond. That is small enough for a dense
ADMM written in a few dozen lines, and it keeps the project free of
extra solver packages, so every step of the method can be read here.

The solver is warm-started: the previous solution is used as the starting
point of the next solve, which is what makes it fast inside a 1 kHz loop
where consecutive problems are almost identical.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as linalg

INF = 1e20


@dataclass
class QPResult:
    x: np.ndarray            # primal solution
    y: np.ndarray            # dual solution (one per constraint row)
    iterations: int
    primal_residual: float   # max |A x - z|
    dual_residual: float     # max |P x + q + A^T y|
    converged: bool


class DenseADMMSolver:
    """Dense ADMM QP solver with warm start and adaptive step size.

    Parameters
    ----------
    rho : initial ADMM step size for inequality rows
    rho_eq_scale : equality rows get rho * rho_eq_scale (a much stiffer
        penalty, standard trick so that equalities converge quickly)
    sigma : tiny regularization of the x-step (keeps K positive definite
        even if P is only semi-definite)
    alpha : over-relaxation factor in (0, 2); 1.6 is the OSQP default
    eps_abs, eps_rel : stopping tolerances
    max_iter : iteration cap per solve
    """

    def __init__(self, rho: float = 0.1, rho_eq_scale: float = 1e3,
                 sigma: float = 1e-6, alpha: float = 1.6,
                 eps_abs: float = 1e-4, eps_rel: float = 1e-4,
                 max_iter: int = 400, adapt_every: int = 25):
        self.rho0 = rho
        self.rho_eq_scale = rho_eq_scale
        self.sigma = sigma
        self.alpha = alpha
        self.eps_abs = eps_abs
        self.eps_rel = eps_rel
        self.max_iter = max_iter
        self.adapt_every = adapt_every
        self.reset()

    def reset(self):
        """Forget the warm start (call when the problem size changes)."""
        self._x = self._z = self._y = None
        self._rho = self.rho0

    def solve(self, P, q, A, lo, up) -> QPResult:
        P = np.asarray(P, float)
        q = np.asarray(q, float)
        A = np.asarray(A, float)
        lo = np.maximum(np.asarray(lo, float), -INF)
        up = np.minimum(np.asarray(up, float), INF)
        n, m = P.shape[0], A.shape[0]

        # --- warm start (only if the sizes still match) --------------------
        if self._x is None or self._x.size != n or self._z.size != m:
            x, z, y = np.zeros(n), np.clip(np.zeros(m), lo, up), np.zeros(m)
        else:
            x, z, y = self._x.copy(), np.clip(self._z, lo, up), self._y.copy()

        is_eq = np.abs(up - lo) < 1e-9
        rho = self._rho

        def rho_vector(r):
            v = np.full(m, r)
            v[is_eq] = r * self.rho_eq_scale
            # rows that are free on both sides carry no information
            v[(lo <= -INF) & (up >= INF)] = 1e-6
            return v

        def factor(r):
            R = rho_vector(r)
            K = P + self.sigma * np.eye(n) + A.T @ (R[:, None] * A)
            return R, linalg.cho_factor(K, lower=True, check_finite=False)

        R, K_fac = factor(rho)
        a = self.alpha
        converged = False
        r_prim = r_dual = np.inf
        it = 0
        for it in range(1, self.max_iter + 1):
            # 1) x-step: (P + sigma I + A^T R A) x~ = sigma x - q + A^T (R z - y)
            rhs = self.sigma * x - q + A.T @ (R * z - y)
            x_t = linalg.cho_solve(K_fac, rhs, check_finite=False)
            z_t = A @ x_t
            # over-relaxation
            x_new = a * x_t + (1.0 - a) * x
            z_rel = a * z_t + (1.0 - a) * z
            # 2) z-step: projection onto the box
            z_new = np.clip(z_rel + y / R, lo, up)
            # 3) dual update
            y = y + R * (z_rel - z_new)
            x, z = x_new, z_new

            if it % 5 == 0 or it == self.max_iter:
                Ax = A @ x
                Px = P @ x
                ATy = A.T @ y
                r_prim = float(np.max(np.abs(Ax - z))) if m else 0.0
                r_dual = float(np.max(np.abs(Px + q + ATy)))
                eps_p = self.eps_abs + self.eps_rel * max(np.max(np.abs(Ax)) if m else 0.0,
                                                          np.max(np.abs(z)) if m else 0.0)
                eps_d = self.eps_abs + self.eps_rel * max(np.max(np.abs(Px)),
                                                          np.max(np.abs(ATy)),
                                                          np.max(np.abs(q)))
                if r_prim <= eps_p and r_dual <= eps_d:
                    converged = True
                    break

                # adaptive rho (OSQP rule): balance primal and dual residuals
                if it % self.adapt_every == 0:
                    num = r_prim / max(np.max(np.abs(Ax)), np.max(np.abs(z)), 1e-10)
                    den = r_dual / max(np.max(np.abs(Px)), np.max(np.abs(ATy)),
                                       np.max(np.abs(q)), 1e-10)
                    new_rho = rho * np.sqrt(num / max(den, 1e-10))
                    new_rho = float(np.clip(new_rho, 1e-6, 1e6))
                    if new_rho > 5.0 * rho or new_rho < 0.2 * rho:
                        rho = new_rho
                        R, K_fac = factor(rho)

        self._x, self._z, self._y, self._rho = x, z, y, rho
        return QPResult(x=x.copy(), y=y.copy(), iterations=it,
                        primal_residual=r_prim, dual_residual=r_dual,
                        converged=converged)
