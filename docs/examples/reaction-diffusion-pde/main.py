# %% [markdown]
# # Reaction-diffusion PDE
#
# A PDE discretized with the method of lines becomes a large ODE system whose
# Jacobian is sparse: each grid point only talks to its neighbours. This
# example solves the Fisher-KPP equation
#
# $$\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2} + r u (1 - u),$$
#
# whose solutions are traveling waves, and uses it to compare the dense and
# sparse linear algebra backends: `matrix_type="faer_dense"` factorizes the
# full $N \times N$ Jacobian, while `matrix_type="faer_sparse"` detects the
# tridiagonal pattern and factorizes only that.

# %%
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from diffsol_jax import ODEProblem, solve

jax.config.update("jax_enable_x64", True)

# %% [markdown]
# Discretize $x \in [0, 100]$ on $N = 256$ points with zero-flux boundaries
# (the edge padding repeats the boundary value). The state is `u` at the grid
# points, and the parameters are the diffusion coefficient and the growth rate.

# %%
N = 256
L = 100.0
x = jnp.linspace(0.0, L, N)
dx = L / (N - 1)


def fisher(u, p, t):
    d, r = p
    uu = jnp.pad(u, 1, mode="edge")
    return d * (uu[:-2] - 2.0 * u + uu[2:]) / dx**2 + r * u * (1.0 - u)


u0 = 1.0 / (1.0 + jnp.exp(x - 10.0))
p = jnp.array([1.0, 1.0])
t_eval = jnp.linspace(0.0, 40.0, 9)

# %% [markdown]
# The two problems differ only in the matrix type. With a sparse matrix type,
# diffsol finds the sparsity pattern of each callback once, when it first
# builds the ODE: it probes the derivatives with NaN inputs, and the NaN
# entries of the outputs are the non-zeros. The pattern is reused for the
# whole solve, so it must not depend on the input values -- do not branch on
# an input to decide which outputs to write.

# %%
dense = ODEProblem(fisher, state=N, params=2, matrix_type="faer_dense")
sparse = ODEProblem(fisher, state=N, params=2, matrix_type="faer_sparse")

TOL = {"rtol": 1e-8, "atol": 1e-8}


def run(prob, p):
    return solve(prob, u0, p, t_eval[0], t_eval[-1], saveat=t_eval, **TOL)


ys_dense = run(dense, p)
ys_sparse = run(sparse, p)
print(jnp.abs(ys_dense - ys_sparse).max())  # 0.0 here: the same steps

# %% [markdown]
# The front starts at $x = 10$ and travels right at the Fisher wave speed
# $2\sqrt{Dr} = 2$.

# %%
fig, ax = plt.subplots(figsize=(8, 3.5))
for t, u in zip(t_eval, ys_sparse):
    ax.plot(x, u, color=plt.cm.viridis(float(t) / float(t_eval[-1])))
ax.set_xlabel("x")
ax.set_ylabel("u")
ax.set_title("Fisher-KPP front every 5 time units")
fig.tight_layout()
fig.savefig("reaction-diffusion-pde.png")

# %% [markdown]
# ![the traveling front](reaction-diffusion-pde.png)
#
# ## The speedup
#
# Both backends take the same BDF steps; the difference is the linear solve
# inside each Newton iteration. Dense LU is $O(N^3)$ per factorization, and
# the tridiagonal factorization is $O(N)$.


# %%
def timed(prob):
    f = jax.jit(lambda p: run(prob, p))
    f(p).block_until_ready()  # compile and warm up
    start = time.perf_counter()
    for _ in range(5):
        f(p).block_until_ready()
    return (time.perf_counter() - start) / 5


print(f"faer_dense:  {1e3 * timed(dense):.0f} ms")  # ~140 ms
print(f"faer_sparse: {1e3 * timed(sparse):.0f} ms")  # ~14 ms

# %% [markdown]
# A tenfold speedup at $N = 256$, and the gap grows with the grid: refining to
# $N = 1024$ multiplies the dense factorization cost by $64$ and the sparse
# one by $4$.
#
# ## Gradients
#
# Gradients go through the sparse backend unchanged. Here is the sensitivity
# of the total mass $\int u \, dx$ at the final time to the two parameters:
# the adjoint and the forward sensitivities agree to the solver accuracy, and
# the dense backend gives the same gradient.


# %%
def mass(prob):
    return lambda p: jnp.sum(run(prob, p)[-1]) * dx


print(jax.grad(mass(sparse))(p), jax.jacfwd(mass(sparse))(p))
print(jax.grad(mass(dense))(p))  # the same as the sparse adjoint
