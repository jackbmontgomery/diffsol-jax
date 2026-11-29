# Getting Started

This page should take you through basic usage of `diffsol-jax`. See "Examples"
on the left for in-depth usage of the wrapper.

## Installation

```bash
pip install diffsol-jax[cpu]
```

or with [uv](https://docs.astral.sh/uv/):

```bash
uv add diffsol-jax[cpu]
```

Requires Python $\geq$ 3.12 and JAX $\geq$ 0.12.

!!! note
    The "cpu" extra is not strictly needed. It is included to download a
    [PJRT C API](https://openxla.org/xla/pjrt) as well as the wrapper. To use
    another plugin instead, one you built yourself from
    [openxla/xla](https://github.com/openxla/xla) for example, or a prebuilt
    `pjrt_c_api_cpu_plugin.so` from [gopjrt](https://github.com/gomlx/gopjrt)'s,
    point the environment variable at it:
    ```bash
    export DIFFSOL_JAX_PJRT_PLUGIN=/path/to/pjrt_c_api_cpu_plugin.so```

## Imports

The wrapper provides a very simple interface with two main objects provided:
`ODEProblem` and the `solve` method.

```python
import jax
import jax.numpy as jnp
from diffsol_jax import ODEProblem, solve
```

## Problem Definition

In a similar rhythm to [DifferentialEquation.jl](https://docs.sciml.ai/DiffEqDocs/stable/),
we define an `ODEProblem` which consists of the vector field, dimensions of the
states and the parameters, the `dtype`, linear algebra type, solver, etc. This
builds the equations that `diffsol` needs. The problem can then be reused for different
initial conditions, parameters, and other things without having to rebuild the equations.

```python
def lotka_volterra(y, p, t):
    alpha, beta, delta, gamma = p
    return jnp.array(
        [alpha * y[0] - beta * y[0] * y[1], delta * y[0] * y[1] - gamma * y[1]]
    )


problem = ODEProblem(lotka_volterra, state=2, params=4)
```

`state=2` and `params=4` indicate flat arrays: one `[2]` state and one `[4]`
parameter vector. To solve the same equations with
a different solver, make another problem: `problem.replace(solver="tsit45")`.

## Solve

We can now solve the problem from `t0` to `t1`. By default, only the solution at
`t1` will be recorded.

```python
y0 = jnp.array([1.0, 0.5])
params = jnp.array([1.5, 1.0, 0.75, 3.0])
t0, t1 = 0.0, 10.0
ys = solve(problem, y0, params, t0, t1)
```

We can pass `saveat` for each time to save in `[t0, t1]`.

```python
saveat = jnp.linspace(t0, t1, 200)
ys = solve(problem, y0, params, t0, t1, saveat=saveat)  # float32[200, 2]
```

`solve` works under `jax.jit`, and under `jax.vmap`: a vmapped axis of `y0` or
of `params` becomes more lanes in **one** batched solve, with the equations of
all the lanes evaluated together:

```python
ys = jax.jit(solve)(problem, y0, params, t0, t1)
many = jax.vmap(solve, (None, None, 0, None, None))(problem, y0, param_batch, t0, t1)
ics = jax.vmap(solve, (None, 0, None, None, None))(problem, y0_batch, params, t0, t1)
```

## Computing Gradients

`jax.grad` uses the `diffsol` adjoint by default; `jax.jacfwd`/`jax.jvp` use
forward sensitivities. Both differentiate `y0` and the parameters:

```python
def loss(p):
    return jnp.sum(solve(problem, y0, p, t0, t1) ** 2)


grad = jax.grad(loss)(params)
jac = jax.jacfwd(lambda p: solve(problem, y0, p, t0, t1))(params)
g_y0 = jax.grad(lambda y0: jnp.sum(solve(problem, y0, params, t0, t1) ** 2))(y0)
```

## Pytrees: The State and the Parameters

`state=` and `params=` each take an int or a **template** pytree those
float-array leaves give the shapes and dtypes. The equations act on one
lane of those pytrees.

```python
problem = ODEProblem(
    lambda y, p, t: {"pos": y["vel"], "vel": -p.k * y["pos"]},
    state={"pos": jnp.zeros(3), "vel": jnp.zeros(3)},
    params=Spring(k=jnp.array(1.0)),
)

ys = solve(problem, {"pos": pos0, "vel": vel0}, params, t0, t1)
ys["pos"]  # [nt, 3]
ys["vel"]  # [nt, 3]
```

## Precision

A problem's `dtype` defaults to `float32` if `jax_enable_x64` is off, or `float64`
once it's on, and runs the solver, its callbacks, and `y0`, `params`, `ys`,
`t0`, `t1`, `saveat` and the gradients all in that dtype:

## Where to Go Next

- [Computing gradients](gradients.md) - the adjoint and forward-sensitivity
  maths.
- [DAEs](dae.md) - algebraic constraints via singular mass matrices.
- [Architecture](architecture.md) - how a JAX function becomes a diffsol
  callback.
- [API reference](api/index.md) - full details on `ODEProblem` and `solve`.
