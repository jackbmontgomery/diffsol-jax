from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp

from . import _equations
from ._layout import Layout
from ._native import Model
from ._types import (
    F32,
    F64,
    DiffsolJaxError,
    DTypeLike,
    LinearSolver,
    MatrixType,
    PyTree,
    Solver,
    solver_dtype,
)


@jax.tree_util.register_static
class ODEProblem:
    """An ODE, or a semi-explicit index-1 DAE, together with the diffsol solver for it.

    The state and the parameters are pytrees, declared by `state=` and `params=`. Each is
    either an int `n`, meaning one flat array of shape `(n,)`, or a template pytree whose
    float-array leaves give the shapes and dtypes.

    Building a problem builds the equations and the diffsol solver, so build it once and
    reuse it across solves. To solve the same equations with different options, use
    [`ODEProblem.replace`][diffsol_jax.ODEProblem.replace].

    Args:
        rhs: the vector field, `rhs(y, p, t) -> y-like`. `y` and the result are in the
            `state` structure, `p` is in the `params` structure, and `t` is a scalar.
        state: the layout of the state: an int, or a template whose every leaf is a float
            array.
        params: the layout of the parameters: an int, `None` for no parameters, or a
            template whose float-array leaves are the parameters. Any other leaf is a
            constant that the equations capture, with its value taken from the template.
        out: `out(y, p, t) -> pytree`, an output to return in place of the state. `ys`
            comes back in its structure.
        mass: the mass matrix action `mass(v, p, t) -> M(t) v`, with `v` in the state
            structure. Must be linear in `v` and must not use `p`.
        algebraic: a `mass` shortcut for a semi-explicit DAE, marking the rows of `rhs`
            that are algebraic constraints: an int (the last entries of the flat state), a
            sequence of `nstates` bools, or a pytree of bools matching `state`.
        root: the event condition `root(y, p, t) -> pytree`, with `y` in the state
            structure. An event fires when any entry of the result crosses zero, and the
            solver applies `reset` to the state at the crossing time. Give `root` and
            `reset` together. If the reset leaves the root function at zero (a bouncing
            ball, whose position stays on the floor), numerical noise can re-trigger the
            event: gate the condition on its direction, for example
            `jnp.where(v < 0, x, 1.0)`.
        reset: the state jump at an event, `reset(y, p, t) -> y-like`: the state the
            solve continues from after a root of `root`.
        solver: the diffsol solver: `"bdf"`, `"esdirk34"`, `"tr_bdf2"`, or `"tsit45"`
            (explicit, so not for a DAE).
        linear_solver: `"default"`, `"lu"`, or `"klu"`. `"klu"` needs a build of the
            native library with diffsol's `suitesparse` feature, which the released
            builds do not enable.
        matrix_type: `"nalgebra_dense"`, `"faer_dense"`, or `"faer_sparse"`.
        max_checkpoints: how many adjoint checkpoints to keep alive at once.
        dtype: the scalar type the solver works in: `float32` or `float64`. Defaults to
            `float32`, or `float64` when `jax_enable_x64` is on.
    """

    def __init__(
        self,
        rhs: Callable,
        state: int | PyTree,
        params: int | PyTree = None,
        *,
        out: Callable | None = None,
        mass: Callable | None = None,
        algebraic: int | Sequence[bool] | PyTree | None = None,
        root: Callable | None = None,
        reset: Callable | None = None,
        solver: Solver = "bdf",
        linear_solver: LinearSolver = "default",
        matrix_type: MatrixType = "nalgebra_dense",
        max_checkpoints: int = 8,
        dtype: DTypeLike | None = None,
    ):
        if not callable(rhs):
            raise DiffsolJaxError("rhs must be a function rhs(y, p, t) -> y-like")
        if mass is not None and algebraic is not None:
            raise DiffsolJaxError("give mass or algebraic, not both")
        if (root is None) != (reset is None):
            raise DiffsolJaxError(
                "give root and reset together: a root without a reset would end the "
                "solve before t1, and a reset alone has nothing to trigger it"
            )
        if max_checkpoints < 1:
            raise DiffsolJaxError("max_checkpoints must be at least 1")
        if linear_solver == "klu":
            raise DiffsolJaxError(
                "linear_solver='klu' needs a build of the native library with diffsol's "
                "suitesparse feature, which this build does not enable"
            )
        # the arguments as given, so that `replace` can rebuild the problem
        self._declared = {
            "rhs": rhs,
            "state": state,
            "params": params,
            "out": out,
            "mass": mass,
            "algebraic": algebraic,
            "root": root,
            "reset": reset,
            "solver": solver,
            "linear_solver": linear_solver,
            "matrix_type": matrix_type,
            "max_checkpoints": max_checkpoints,
            "dtype": dtype,
        }
        self.solver, self.linear_solver = solver, linear_solver
        self.matrix_type, self.max_checkpoints = matrix_type, max_checkpoints

        self.dtype = solver_dtype(dtype)
        if self.dtype == F64 and not jax.config.read("jax_enable_x64"):
            raise DiffsolJaxError("dtype=float64 needs jax_enable_x64")

        self.state = Layout(state, "state", self.dtype, constants=False)
        self.params = Layout(params, "params", self.dtype)
        if self.state.n < 1:
            raise DiffsolJaxError("state must have at least one entry")
        self.nstates, self.nparams = self.state.n, self.params.n
        # what `ys` comes back in: the state, or whatever `out` returns
        self.solution = _equations.solution_layout(
            out, self.state, self.params, self.dtype
        )
        self.nout = 0 if out is None else self.solution.n
        self.nsolution = self.solution.n

        flat_mass = self._flat_mass(mass, algebraic)
        if flat_mass is not None and solver == "tsit45":
            raise DiffsolJaxError(
                "a problem with a mass matrix (a DAE) needs an implicit solver: "
                "solver='bdf', 'esdirk34' or 'tr_bdf2'"
            )
        self.nroots = 0
        flat_root = flat_reset = None
        if root is not None:
            roots = _equations.traced_layout(
                root, "root", self.state, self.params, self.dtype
            )
            if roots.n < 1:
                raise DiffsolJaxError("root must have at least one entry")
            self.nroots = roots.n
            flat_root = _equations.over_flat(
                root, "root", self.state, self.params, roots
            )
            flat_reset = _equations.over_flat(
                reset, "reset", self.state, self.params, self.state
            )
        self.eq = _equations.build(
            rhs,
            out,
            flat_mass,
            flat_root,
            flat_reset,
            self.nroots,
            self.state,
            self.params,
            self.solution,
            self.dtype,
        )
        self._model = Model(
            self.eq,
            solver=solver,
            linear_solver=linear_solver,
            matrix_type=matrix_type,
            max_checkpoints=max_checkpoints,
        )

    def _flat_mass(self, mass, algebraic):
        """The mass matrix action over the flat state, from `mass` or the `algebraic` mask."""
        if algebraic is not None:
            return _equations.diagonal_mass(self.state.mask(algebraic), self.dtype)
        flat_mass = _equations.over_flat(
            mass, "mass", self.state, self.params, self.state
        )
        if flat_mass is not None:
            _equations.check_mass_is_linear(
                flat_mass, self.nstates, self.nparams, self.dtype
            )
        return flat_mass

    def __repr__(self):
        parts = [repr(self.state), repr(self.params)]
        if self.solution is not self.state:
            parts.append(repr(self.solution))
        parts.append(f"solver={self.solver!r}")
        if self.dtype != F32:
            parts.append(f"dtype={self.dtype.name}")
        return f"ODEProblem({', '.join(parts)})"

    def replace(self, **changes) -> "ODEProblem":
        """Returns a new problem with the given constructor arguments replaced.

        For example, `problem.replace(solver="tsit45")`. The new problem has its own
        diffsol solver; the original is unchanged.
        """
        unknown = set(changes) - set(self._declared)
        if unknown:
            raise DiffsolJaxError(f"replace got unknown arguments: {sorted(unknown)}")
        return ODEProblem(**{**self._declared, **changes})

    def _pack(self, y0, params) -> jax.Array:
        """The internal parameter vector `[params, y0]` of one lane. A `jax.vmap` over either
        batches it through `concatenate` and into the lanes of one batched solve."""
        hint = "batch with jax.vmap rather than by adding axes to the leaves"
        return jnp.concatenate(
            [
                self.params.ravel(params, hint=hint),
                self.state.ravel(y0, "y0", hint=hint),
            ]
        )

    def _unpack(self, ys: jax.Array):
        """`ys [..., nt, nsolution]` as the solution pytree, each leaf `[..., nt, *shape]`."""
        return self.solution.unpack(ys)

    def clear_checkpoints(self):
        """Frees the adjoint checkpoints currently kept alive."""
        self._model.clear_checkpoints()

    def num_checkpoints(self) -> int:
        """The number of adjoint checkpoints currently kept alive."""
        return self._model.num_checkpoints()

    def num_recomputes(self) -> int:
        """How many backward solves had to re-run their forward solve, because the
        checkpoint had been evicted."""
        return self._model.num_recomputes()

    def callback_stats(self, nbatch: int, reset: bool = False):
        """The callback counters `(ncalls, nstaged, nviews)` for the given batch size."""
        return self._model.callback_stats(nbatch, reset)
