"""Tests of discrete events: a `root` condition that triggers a `reset` of the state."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffsol_jax import DiffsolJaxError, ODEProblem, solve

jax.config.update("jax_enable_x64", True)

SOLVERS = ["bdf", "esdirk34", "tr_bdf2", "tsit45"]
TOL = {"rtol": 1e-10, "atol": 1e-10}

# dosing: y' = -a y, with a dose of `D` added when y decays to `TH`
TH, D = 0.5, 0.7
A = jnp.array([1.0])
Y0 = jnp.array([1.0])
T_EVAL = jnp.linspace(0.0, 2.2, 12)
T0, T1 = T_EVAL[0], T_EVAL[-1]


def dosing_problem(**kw):
    kw.setdefault("dtype", jnp.float64)
    return ODEProblem(
        lambda y, p, t: -p[0] * y,
        state=1,
        params=1,
        root=lambda y, p, t: y[0] - TH,
        reset=lambda y, p, t: y + D,
        **kw,
    )


DOSING = dosing_problem()


def dosing(y0, p, problem=DOSING, **kw):
    return solve(problem, y0, p, T0, T1, saveat=T_EVAL, **{**TOL, **kw})


def dosing_exact(t):
    """Doses at t1 and t2, within the first three dosing intervals."""
    t = np.asarray(t)
    t1 = np.log(1.0 / TH)
    t2 = t1 + np.log((TH + D) / TH)
    y = np.where(t < t1, np.exp(-t), (TH + D) * np.exp(-(t - t1)))
    y = np.where(t < t2, y, (TH + D) * np.exp(-(t - t2)))
    return y[:, None]


@pytest.mark.parametrize("solver", SOLVERS)
def test_dosing_matches_analytic(solver):
    ys = dosing(Y0, A, dosing_problem(solver=solver))
    np.testing.assert_allclose(ys, dosing_exact(T_EVAL), rtol=1e-6, atol=1e-8)


def test_events_under_jit():
    ys = jax.jit(lambda y0, p: dosing(y0, p))(Y0, A)
    np.testing.assert_allclose(ys, dosing_exact(T_EVAL), rtol=1e-6, atol=1e-8)


# the bouncing ball: the reset leaves the position on the floor, so the root is
# gated to downward crossings to not re-trigger on numerical noise
G, E = 9.81, 0.8
BALL_P = jnp.array([G, E])
BALL_T = jnp.linspace(0.0, 1.1, 12)


def ball_exact(t):
    t = np.asarray(t)
    t1 = np.sqrt(2.0 / G)
    v1 = E * G * t1
    dt = t - t1
    x = np.where(dt < 0.0, 1.0 - 0.5 * G * t**2, v1 * dt - 0.5 * G * dt**2)
    v = np.where(dt < 0.0, -G * t, v1 - G * dt)
    return np.stack([x, v], axis=-1)


@pytest.mark.parametrize("solver", SOLVERS)
def test_bouncing_ball_matches_analytic(solver):
    problem = ODEProblem(
        lambda y, p, t: jnp.array([y[1], -p[0]]),
        state=2,
        params=2,
        root=lambda y, p, t: jnp.where(y[1] < 0, y[0], 1.0),
        reset=lambda y, p, t: jnp.array([y[0], -p[1] * y[1]]),
        solver=solver,
        dtype=jnp.float64,
    )
    y0 = jnp.array([1.0, 0.0])
    ys = solve(problem, y0, BALL_P, 0.0, BALL_T[-1], saveat=BALL_T, **TOL)
    np.testing.assert_allclose(ys, ball_exact(BALL_T), rtol=1e-6, atol=1e-8)


def test_pytree_state_events():
    problem = ODEProblem(
        lambda y, p, t: {"x": y["v"], "v": -p[0] * jnp.ones_like(y["v"])},
        state={"x": jnp.zeros(1), "v": jnp.zeros(1)},
        params=2,
        root=lambda y, p, t: jnp.where(y["v"][0] < 0, y["x"][0], 1.0),
        reset=lambda y, p, t: {"x": y["x"], "v": -p[1] * y["v"]},
        dtype=jnp.float64,
    )
    y0 = {"x": jnp.array([1.0]), "v": jnp.array([0.0])}
    ys = solve(problem, y0, BALL_P, 0.0, BALL_T[-1], saveat=BALL_T, **TOL)
    expected = ball_exact(BALL_T)
    np.testing.assert_allclose(ys["x"][:, 0], expected[:, 0], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(ys["v"][:, 0], expected[:, 1], rtol=1e-6, atol=1e-8)


def finite_difference(f, x, eps=1e-6):
    basis = jnp.eye(x.shape[0])
    return jnp.array([(f(x + eps * e) - f(x - eps * e)) / (2 * eps) for e in basis])


def test_grad_through_events_matches_analytic():
    def last(y0, p):
        return dosing(y0, p)[-1, 0]

    dy0, dp = jax.grad(last, argnums=(0, 1))(Y0, A)
    y_last = last(Y0, A)
    np.testing.assert_allclose(dy0, y_last / Y0, rtol=1e-4)
    np.testing.assert_allclose(dp, -float(T1) * y_last, rtol=1e-4)
    np.testing.assert_allclose(
        finite_difference(lambda y0: last(y0, A), Y0), dy0, rtol=1e-4
    )
    np.testing.assert_allclose(
        finite_difference(lambda p: last(Y0, p), A), dp, rtol=1e-4
    )


def test_jacfwd_through_events_matches_grad():
    def last(y0, p):
        return dosing(y0, p)[-1, 0]

    g = jax.grad(last, argnums=(0, 1))(Y0, A)
    j = jax.jacfwd(last, argnums=(0, 1))(Y0, A)
    np.testing.assert_allclose(j[0], g[0], rtol=1e-12)
    np.testing.assert_allclose(j[1], g[1], rtol=1e-12)


def test_grad_bouncing_ball_matches_finite_differences():
    problem = ODEProblem(
        lambda y, p, t: jnp.array([y[1], -p[0]]),
        state=2,
        params=2,
        root=lambda y, p, t: jnp.where(y[1] < 0, y[0], 1.0),
        reset=lambda y, p, t: jnp.array([y[0], -p[1] * y[1]]),
        dtype=jnp.float64,
    )
    y0 = jnp.array([1.0, 0.0])

    def final_height(p):
        ys = solve(problem, y0, p, 0.0, BALL_T[-1], saveat=BALL_T, **TOL)
        return ys[-1, 0]

    grad = jax.grad(final_height)(BALL_P)
    np.testing.assert_allclose(
        finite_difference(final_height, BALL_P), grad, rtol=1e-4
    )


def test_root_without_reset_raises():
    with pytest.raises(DiffsolJaxError, match="root and reset together"):
        ODEProblem(lambda y, p, t: -y, state=1, params=1, root=lambda y, p, t: y[0])
    with pytest.raises(DiffsolJaxError, match="root and reset together"):
        ODEProblem(lambda y, p, t: -y, state=1, params=1, reset=lambda y, p, t: y)


def test_adjoint_with_events_raises():
    with pytest.raises(DiffsolJaxError, match="ad='forward'"):
        dosing(Y0, A, ad="adjoint")


def test_vmap_with_events_matches_loop():
    """Events are unavailable in a batched diffsol solve, so vmap falls back to
    solving the lanes one at a time."""
    y0s = jnp.array([[1.0], [0.9], [1.4]])
    batched = jax.vmap(lambda y0: dosing(y0, A))(y0s)
    looped = jnp.stack([dosing(y0, A) for y0 in y0s])
    np.testing.assert_array_equal(batched, looped)

    ps = jnp.array([[1.0], [0.7]])
    batched = jax.vmap(lambda p: dosing(Y0, p))(ps)
    looped = jnp.stack([dosing(Y0, p) for p in ps])
    np.testing.assert_array_equal(batched, looped)


def test_vmap_grad_with_events_matches_loop():
    y0s = jnp.array([[1.0], [0.9], [1.4]])
    f = jax.grad(lambda y0: dosing(y0, A)[-1, 0])
    batched = jax.vmap(f)(y0s)
    looped = jnp.stack([f(y0) for y0 in y0s])
    np.testing.assert_array_equal(batched, looped)


def test_replace_keeps_events():
    ys = dosing(Y0, A, DOSING.replace(solver="tsit45"))
    np.testing.assert_allclose(ys, dosing_exact(T_EVAL), rtol=1e-6, atol=1e-8)
