"""The small ADMM QP solver must agree with a general-purpose reference."""
import numpy as np
import pytest

from controllers.qp_solver import DenseADMMSolver

scipy_optimize = pytest.importorskip("scipy.optimize")


def _random_qp(rng, n=8, m_eq=2, m_in=6):
    """min 1/2 x^T P x + q^T x  s.t.  A_eq x = b,  lo <= A_in x <= up."""
    L = rng.normal(size=(n, n))
    P = L @ L.T + 0.5 * np.eye(n)            # symmetric positive definite
    q = rng.normal(size=n)
    A_eq = rng.normal(size=(m_eq, n))
    x_feas = rng.normal(size=n)              # guarantees a feasible problem
    b = A_eq @ x_feas
    A_in = rng.normal(size=(m_in, n))
    lo = A_in @ x_feas - rng.uniform(0.1, 1.0, m_in)
    up = A_in @ x_feas + rng.uniform(0.1, 1.0, m_in)
    return P, q, A_eq, b, A_in, lo, up


def _reference(P, q, A_eq, b, A_in, lo, up):
    cons = [{"type": "eq", "fun": lambda x: A_eq @ x - b},
            {"type": "ineq", "fun": lambda x: A_in @ x - lo},
            {"type": "ineq", "fun": lambda x: up - A_in @ x}]
    res = scipy_optimize.minimize(lambda x: 0.5 * x @ P @ x + q @ x, np.zeros(len(q)),
                                  jac=lambda x: P @ x + q, constraints=cons,
                                  method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    assert res.success
    return res.x


@pytest.mark.parametrize("seed", range(5))
def test_matches_reference(seed):
    rng = np.random.default_rng(seed)
    P, q, A_eq, b, A_in, lo, up = _random_qp(rng)
    A = np.vstack([A_eq, A_in])
    solver = DenseADMMSolver(eps_abs=1e-7, eps_rel=1e-7, max_iter=20000)
    res = solver.solve(P, q, A, np.concatenate([b, lo]), np.concatenate([b, up]))
    x_ref = _reference(P, q, A_eq, b, A_in, lo, up)
    assert res.converged
    assert np.allclose(res.x, x_ref, atol=1e-3)


def test_unconstrained_minimum_is_inside_the_box():
    # 1/2 x^2 - x has its minimum at x = 1, which lies inside [-5, 5]
    solver = DenseADMMSolver(eps_abs=1e-8, eps_rel=1e-8, max_iter=5000)
    res = solver.solve(np.eye(1), np.array([-1.0]), np.eye(1), np.array([-5.0]), np.array([5.0]))
    assert res.x[0] == pytest.approx(1.0, abs=1e-4)


def test_active_bound():
    # same cost, but x <= 0.3 is now active: the answer is the bound itself
    solver = DenseADMMSolver(eps_abs=1e-8, eps_rel=1e-8, max_iter=5000)
    res = solver.solve(np.eye(1), np.array([-1.0]), np.eye(1), np.array([-5.0]), np.array([0.3]))
    assert res.x[0] == pytest.approx(0.3, abs=1e-4)
