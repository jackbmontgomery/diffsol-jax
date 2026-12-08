"""Tests of the linear algebra backends: every matrix type with every linear solver."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffsol_jax import ODEProblem, solve

jax.config.update("jax_enable_x64", True)

T_EVAL = jnp.array([0.0, 0.5, 1.0, 2.0, 4.0])
T0, T1 = T_EVAL[0], T_EVAL[-1]
X0 = 0.1
Y0 = jnp.array([X0])
P = jnp.array([1.2, 1.5])
TOL = {"rtol": 1e-10, "atol": 1e-10}
F64 = jnp.float64

MATRIX_TYPES = ["nalgebra_dense", "faer_dense", "faer_sparse"]
# klu needs diffsol's suitesparse feature, which this build does not enable
BACKENDS = list(itertools.product(MATRIX_TYPES, ["default", "lu"]))


def logistic_problem(**kw):
    return ODEProblem(
        lambda x, p, t: p[0] * x * (1.0 - x / p[1]), state=1, params=2, dtype=F64, **kw
    )


def logistic_exact(p, t):
    r, k = p
    return X0 * k * jnp.exp(r * t) / (k - X0 + X0 * jnp.exp(r * t))


def finite_difference(f, p, h=1e-6):
    basis = jnp.eye(p.shape[0])
    return jnp.array([(f(p + h * e) - f(p - h * e)) / (2 * h) for e in basis])


@pytest.mark.parametrize("matrix_type,linear_solver", BACKENDS)
def test_logistic_matches_analytic(matrix_type, linear_solver):
    problem = logistic_problem(matrix_type=matrix_type, linear_solver=linear_solver)
    ys = solve(problem, Y0, P, T0, T1, saveat=T_EVAL, **TOL)
    np.testing.assert_allclose(ys[:, 0], logistic_exact(P, T_EVAL), rtol=1e-7)


@pytest.mark.parametrize("matrix_type,linear_solver", BACKENDS)
@pytest.mark.parametrize("ad", ["adjoint", "forward"])
def test_grad(matrix_type, linear_solver, ad):
    problem = logistic_problem(matrix_type=matrix_type, linear_solver=linear_solver)

    def loss(p):
        return jnp.sum(solve(problem, Y0, p, T0, T1, saveat=T_EVAL, **TOL, ad=ad) ** 2)

    grad = jax.jit(jax.grad(loss))(P)
    np.testing.assert_allclose(grad, finite_difference(loss, P), rtol=1e-5)


# the heat equation on N points, whose Jacobian is tridiagonal: what faer_sparse is for
N = 16
U0 = jnp.sin(jnp.pi * (jnp.arange(N) + 1) / (N + 1))
HEAT_P = jnp.array([0.8])
HEAT_T = jnp.array([0.0, 0.05, 0.2, 0.5])


def heat_rhs(x, p, t):
    u = jnp.pad(x, 1)
    return p[0] * (u[:-2] - 2.0 * x + u[2:])


def heat_problem(**kw):
    kw.setdefault("matrix_type", "faer_sparse")
    return ODEProblem(heat_rhs, state=N, params=1, dtype=F64, **kw)


def heat(p, problem, **kw):
    return solve(problem, U0, p, HEAT_T[0], HEAT_T[-1], saveat=HEAT_T, **TOL, **kw)


def test_sparse_heat_matches_dense():
    dense = heat(HEAT_P, heat_problem(matrix_type="nalgebra_dense"))
    sparse = heat(HEAT_P, heat_problem())
    np.testing.assert_allclose(sparse, dense, rtol=1e-8)


@pytest.mark.parametrize("ad", ["adjoint", "forward"])
def test_sparse_heat_grad(ad):
    # the problems stay in locals: a solve must not outlive its ODEProblem
    sparse, dense = heat_problem(), heat_problem(matrix_type="nalgebra_dense")

    def loss(problem):
        return lambda p: jnp.sum(heat(p, problem, ad=ad)[-1] ** 2)

    grad = jax.jit(jax.grad(loss(sparse)))(HEAT_P)
    expected = jax.grad(loss(dense))(HEAT_P)
    np.testing.assert_allclose(grad, expected, rtol=1e-8)


def test_sparse_vmap_matches_a_loop():
    problem = heat_problem()
    params = jnp.array([[0.5], [0.8], [1.3]])
    ys = jax.jit(jax.vmap(lambda p: heat(p, problem)))(params)
    loop = jnp.stack([heat(p, problem) for p in params])
    np.testing.assert_allclose(ys, loop, rtol=1e-7)


def test_sparse_out():
    """`out` brings the out_sens and out_adjoint patterns into the sparsity probe."""
    problem = heat_problem(out=lambda x, p, t: jnp.array([jnp.sum(x), x[0]]))
    ys = heat(HEAT_P, problem)
    expected = heat(HEAT_P, heat_problem())
    np.testing.assert_allclose(ys[:, 0], jnp.sum(expected, axis=1), rtol=1e-8)

    def loss(p):
        return jnp.sum(heat(p, problem) ** 2)

    np.testing.assert_allclose(
        jax.grad(loss)(HEAT_P), finite_difference(loss, HEAT_P), rtol=1e-5
    )


def test_sparse_dae():
    """A mass matrix brings the mass pattern into the sparsity probe."""

    def rhs(x, p, t):
        return jnp.array([-p[0] * x[0], x[1] - p[1] * x[0]])

    def problem(matrix_type):
        return ODEProblem(
            rhs, state=2, params=2, algebraic=1, dtype=F64, matrix_type=matrix_type
        )

    p = jnp.array([0.7, 2.0])
    y0 = jnp.array([1.0, 2.0])
    t = jnp.array([0.0, 0.5, 1.0, 2.0])
    ys = solve(problem("faer_sparse"), y0, p, t[0], t[-1], saveat=t, **TOL)
    y = jnp.exp(-p[0] * t)
    np.testing.assert_allclose(ys, jnp.stack([y, p[1] * y], axis=-1), rtol=1e-6)


def test_sparse_events():
    """`root` and `reset` bring their patterns into the sparsity probe."""
    th, d = 0.5, 0.7

    def problem(matrix_type):
        return ODEProblem(
            lambda y, p, t: -p[0] * y,
            state=1,
            params=1,
            root=lambda y, p, t: y[0] - th,
            reset=lambda y, p, t: y + d,
            dtype=F64,
            matrix_type=matrix_type,
        )

    t = jnp.linspace(0.0, 2.2, 12)
    args = (jnp.array([1.0]), jnp.array([1.0]), t[0], t[-1])
    sparse = solve(problem("faer_sparse"), *args, saveat=t, **TOL)
    dense = solve(problem("nalgebra_dense"), *args, saveat=t, **TOL)
    np.testing.assert_allclose(sparse, dense, rtol=1e-8)


@pytest.mark.parametrize("matrix_type", MATRIX_TYPES)
def test_klu_needs_suitesparse(matrix_type):
    problem = logistic_problem(matrix_type=matrix_type, linear_solver="klu")
    with pytest.raises(Exception, match="Klu solver not supported"):
        solve(problem, Y0, P, T0, T1, saveat=T_EVAL, **TOL)
