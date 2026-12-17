 diffsol-jax

diffsol-jax exposes [diffsol](https://github.com/martinjrobins/diffsol), a Rust
library of ODE and DAE solvers, as JAX operations. You write the equations as
ordinary `jax.numpy` functions; the solves run in diffsol.

Features include:

- FFI calls are wrapped as primitive operations supporting `jacfwd` and
  `jacrev`;
- Double and single precision;
- Forward and adjoint gradient computations;
- Semi-explicit DAE support;
- Discrete events: a root condition that triggers a reset of the state;
- Vectorized solves are solved as lanes on a single solve;
- Using PyTrees as the state;
- Support for neural differential equations;
- Sparse jacobians via the `faer_sparse` linear algebra backend;

## Sharp Bits

- **CPU only, for now.**
- **No higher-order derivatives.** `grad(grad(...))` does not work.
- **Small non-stiff problems are slow.** Each solver callback carries a fixed
  overhead of a few microseconds, which is the whole runtime for a two-state
  system: on those, an unbatched solve is an order of magnitude faster in
  [diffrax](https://github.com/patrick-kidger/diffrax).

## Installation

```bash
pip install "diffsol-jax[cpu]"
```

Requires Python 3.12+ and JAX 0.12+. The `cpu` extra installs a CPU PJRT plugin,
which the library needs to compile its callbacks. See
[Getting started](getting-started.md) for using a plugin of your own.

## Quick Example

```python
import jax
import jax.numpy as jnp
from diffsol_jax import ODEProblem, solve


def lotka_volterra(y, p, t):
    alpha, beta, delta, gamma = p
    return jnp.array(
        [alpha * y[0] - beta * y[0] * y[1], delta * y[0] * y[1] - gamma * y[1]]
    )


problem = ODEProblem(lotka_volterra, state=2, params=4)

y0 = jnp.array([1.0, 0.5])
params = jnp.array([1.5, 1.0, 0.75, 3.0])
t0, t1 = 0.0, 10.0
saveat = jnp.linspace(t0, t1, 200)

ys = solve(problem, y0, params, t0, t1, saveat=saveat)  # [200, 2]
```

Here, an `ODEProblem` holds the equations and the solver, and `solve` integrates
it. The default solver is `bdf`, diffsol's variable-order BDF method. It can
then be differentiated as native JAX operation:

```python
def loss(p):
    return jnp.sum(solve(problem, y0, p, t0, t1, saveat=saveat) ** 2)


grads = jax.grad(loss)(params)
```

## Next Steps

Have a look at the [Getting started](getting-started.md) page, then the
"Examples" on the sidebar for complete programs such as training a neural ODE.

For the solvers themselves, their methods, error control and the underlying
adjoint, see the [diffsol book](https://martinjrobins.github.io/diffsol/).

## See Also: Other Libraries in the JAX Ecosystem

**Always useful**  
[Equinox](https://github.com/patrick-kidger/equinox): neural networks and
everything not already in core JAX!  
[jaxtyping](https://github.com/patrick-kidger/jaxtyping): type annotations for
shape/dtype of arrays.

**Deep learning**  
[Optax](https://github.com/deepmind/optax): first-order gradient (SGD, Adam,...)
optimisers.  
[paramax](https://github.com/danielward27/paramax): parameterizations and
constraints for PyTrees.

**Scientific computing**  
[diffrax](https://github.com/patrick-kidger/diffrax): numerical differential
equation solvers in pure JAX.  
[Optimistix](https://github.com/patrick-kidger/optimistix): root finding,
minimisation, fixed points, and least squares.  
[Lineax](https://github.com/patrick-kidger/lineax): linear solvers.  
[BlackJAX](https://github.com/blackjax-devs/blackjax): probabilistic+Bayesian
sampling.  
[sympy2jax](https://github.com/patrick-kidger/sympy2jax): SymPy<->JAX
conversion; train symbolic expressions via gradient descent.  
[PySR](https://github.com/milesCranmer/PySR): symbolic regression. (Non-JAX
honourable mention!)

**Awesome JAX**  
[Awesome JAX](https://github.com/n2cholas/awesome-jax): a longer list of other
JAX projects.
