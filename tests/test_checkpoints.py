"""Tests of the adjoint checkpoint store: eviction, recomputation, and the handle keys."""

import jax
import jax.numpy as jnp
import numpy as np
from diffsol_jax import _primitives, solve
from helpers import X0, finite_difference, logistic_problem

T_EVAL = jnp.array([0.0, 0.5, 1.0, 2.0, 4.0])
T0, T1 = T_EVAL[0], T_EVAL[-1]
Y0 = jnp.array([X0])
TOL = {"rtol": 1e-10, "atol": 1e-10}
# the primitives take every solve option explicitly; `_fwd` and `_bkwd` must pass the same
# ones, or the backward solve would miss the checkpoint of the forward solve
PRIM_KW = {**TOL, "max_steps": 10_000}

LOGISTIC = logistic_problem()


def test_evicted_checkpoint_is_recomputed():
    problem = LOGISTIC.replace(max_checkpoints=1)
    p = jnp.array([1.0, 1.0])

    def f(p):
        return solve(problem, Y0, p, T0, T1, saveat=T_EVAL, **TOL)

    ys, vjp = jax.vjp(f, p)
    (expected,) = vjp(jnp.ones_like(ys))
    assert problem.num_recomputes() == 0
    # a second forward solve frees the first checkpoint
    jax.vjp(f, jnp.array([2.0, 1.0]))
    (grad,) = vjp(jnp.ones_like(ys))
    assert problem.num_recomputes() == 1
    np.testing.assert_allclose(grad, expected, rtol=1e-12)


def test_grad_of_scan_with_more_solves_than_checkpoints():
    problem = LOGISTIC.replace(max_checkpoints=2)

    def f(p):
        def body(acc, r):
            return acc + jnp.sum(
                solve(problem, Y0, p * r, T0, T1, saveat=T_EVAL, **TOL) ** 2
            ), None

        return jax.lax.scan(body, 0.0, jnp.linspace(0.8, 1.2, 6))[0]

    p = jnp.array([1.0, 1.5])
    grad = jax.jit(jax.grad(f))(p)
    np.testing.assert_allclose(grad, finite_difference(f, p), rtol=1e-5)
    assert problem.num_recomputes() > 0


def _bkwd(problem, handle, params, ct, **over):
    """Call the backward primitive directly, as a wrong residual would reach it."""
    kw = {"problem": problem, **PRIM_KW, **over}
    prim = _primitives.VjpBkwd(
        jax.typeof(handle),
        jax.typeof(params),
        jax.typeof(T0),
        jax.typeof(T_EVAL),
        jax.typeof(ct),
        **kw,
    )
    return prim(handle, params, T0, T_EVAL, ct)


def _fwd(problem, params, **over):
    kw = {"problem": problem, **PRIM_KW, **over}
    prim = _primitives._VjpFwdOp(
        jax.typeof(params), jax.typeof(T0), jax.typeof(T_EVAL), **kw
    )
    return prim(params, T0, T_EVAL)


def test_handle_with_other_params_is_not_used():
    p1, p2 = jnp.array([[1.0, 1.0, X0]]), jnp.array([[2.0, 1.5, X0]])
    ys, h1 = _fwd(LOGISTIC, p1)
    ct = jnp.ones_like(ys)
    expected = _bkwd(LOGISTIC, _fwd(LOGISTIC, p2)[1], p2, ct)
    before = LOGISTIC.num_recomputes()
    grad = _bkwd(LOGISTIC, h1, p2, ct)  # the handle of p1 with the params p2
    assert LOGISTIC.num_recomputes() == before + 1
    np.testing.assert_allclose(grad, expected, rtol=1e-12)


def test_mixed_handles_are_not_used():
    p = jnp.array([[1.0, 1.0, X0], [2.0, 1.5, X0]])
    ys, h = _fwd(LOGISTIC, p)
    ct = jnp.ones_like(ys)
    expected = _bkwd(LOGISTIC, h, p, ct)
    _, other = _fwd(LOGISTIC, p[1:])
    before = LOGISTIC.num_recomputes()
    grad = _bkwd(LOGISTIC, h.at[1].set(other[0]), p, ct)
    assert LOGISTIC.num_recomputes() == before + 1
    np.testing.assert_allclose(grad, expected, rtol=1e-12)


def test_handle_with_other_max_steps_is_not_used():
    """`max_steps` is part of the checkpoint key: a backward solve under a different budget
    runs the forward solve again rather than reusing the checkpoint."""
    p = jnp.array([[1.0, 1.0, X0]])
    ys, h = _fwd(LOGISTIC, p)
    ct = jnp.ones_like(ys)
    expected = _bkwd(LOGISTIC, h, p, ct)
    before = LOGISTIC.num_recomputes()
    grad = _bkwd(LOGISTIC, h, p, ct, max_steps=9_999)
    assert LOGISTIC.num_recomputes() == before + 1
    np.testing.assert_allclose(grad, expected, rtol=1e-12)
