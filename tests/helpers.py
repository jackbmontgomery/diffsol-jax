"""Problems and checks shared across the test files."""

import jax.numpy as jnp
from diffsol_jax import ODEProblem

X0 = 0.1


def logistic_rhs(x, p, t):
    return p[0] * x * (1.0 - x / p[1])


def logistic_problem(**kw):
    return ODEProblem(logistic_rhs, state=1, params=2, **kw)


def logistic_exact(p, t):
    r, k = p
    return X0 * k * jnp.exp(r * t) / (k - X0 + X0 * jnp.exp(r * t))


def finite_difference(f, x, eps=1e-6):
    basis = jnp.eye(x.shape[0])
    return jnp.array([(f(x + eps * e) - f(x - eps * e)) / (2 * eps) for e in basis])
