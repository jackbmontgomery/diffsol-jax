import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from diffsol_jax import ODEProblem, solve

jax.config.update("jax_enable_x64", True)

RTOL, ATOL = 1e-6, 1e-8


def robertson_rhs(x, p, t):
    k1, k2, k3 = p
    return jnp.array(
        [
            -k1 * x[0] + k3 * x[1] * x[2],
            k1 * x[0] - k2 * x[1] ** 2 - k3 * x[1] * x[2],
            k2 * x[1] ** 2,
        ]
    )


def lv_rhs(x, p, t):
    a, b, c, d = p
    return jnp.array([a * x[0] - b * x[0] * x[1], c * x[0] * x[1] - d * x[1]])


def osc_rhs(x, p, t):
    k, beta, damp = p
    n = x.shape[0] // 2
    q, v = x[:n], x[n:]
    qe = jnp.concatenate([jnp.zeros(1), q, jnp.zeros(1)])  # fixed ends
    d = qe[1:] - qe[:-1]
    f = k * d + beta * d**3
    return jnp.concatenate([v, f[1:] - f[:-1] - damp * v])


def osc_init(n):
    i = np.arange(1, n + 1)
    return np.concatenate([np.exp(-((i - (n + 1) / 2) ** 2)), np.zeros(n)])


def lane_scale(B):
    return 1.0 + 0.1 * np.arange(B) / max(B, 1)


def models(oscillator_sizes):
    out = {
        "robertson": {
            "nstates": 3,
            "nparams": 3,
            "rhs": robertson_rhs,
            "y0": np.array([1.0, 0.0, 0.0]),
            "params": lambda B: np.stack(
                [0.04 * lane_scale(B), 3e7 * np.ones(B), 1e4 * lane_scale(B)], axis=-1
            ),
            "t_eval": np.concatenate([[0.0], np.logspace(-4, 4, 40)]),
            "solver": "bdf",
            "diffrax_solver": lambda: diffrax.Kvaerno5(),
            "dt0": 1e-6,
            "label": "Robertson (stiff)",
            "methods": "bdf / Kvaerno5",
        },
        "lotka_volterra": {
            "nstates": 2,
            "nparams": 4,
            "rhs": lv_rhs,
            "y0": np.array([10.0, 5.0]),
            "params": lambda B: np.stack(
                [
                    1.5 * lane_scale(B),
                    np.ones(B),
                    0.1 * np.ones(B),
                    3.0 * lane_scale(B),
                ],
                axis=-1,
            ),
            "t_eval": np.linspace(0.0, 20.0, 41),
            "solver": "tsit45",
            "diffrax_solver": lambda: diffrax.Tsit5(),
            "dt0": None,
            "label": "Lotka-Volterra",
            "methods": "tsit45 / Tsit5",
        },
    }
    for n in oscillator_sizes:
        out[f"oscillators_{n}"] = {
            "nstates": 2 * n,
            "nparams": 3,
            "rhs": osc_rhs,
            "y0": osc_init(n),
            "params": lambda B: np.stack(
                [lane_scale(B), 0.1 * np.ones(B), 0.05 * np.ones(B)], axis=-1
            ),
            "t_eval": np.linspace(0.0, 20.0, 41),
            "solver": "tsit45",
            "diffrax_solver": lambda: diffrax.Tsit5(),
            "dt0": None,
            "label": f"oscillators N={n}",
            "methods": "tsit45 / Tsit5",
        }
    return out


def timings(fn, budget=1.0, min_runs=5, max_runs=20):
    fn()
    times = []
    start = time.perf_counter()
    while len(times) < max_runs and (
        len(times) < min_runs or time.perf_counter() - start < budget
    ):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    q1, med, q3 = np.percentile(times, [25, 50, 75])
    return {"median": float(med), "iqr": float(q3 - q1), "runs": len(times)}


def diffsol_jax_fns(m, B):
    t_eval = jnp.asarray(m["t_eval"])
    y0 = jnp.asarray(m["y0"])
    problem = ODEProblem(
        m["rhs"],
        state=m["nstates"],
        params=m["nparams"],
        solver=m["solver"],
        max_checkpoints=1,  # cleared after each gradient timing anyway
        dtype=jnp.float64,
    )

    def run(p):
        return jax.vmap(
            lambda q: solve(
                problem,
                y0,
                q,
                t_eval[0],
                t_eval[-1],
                saveat=t_eval,
                rtol=RTOL,
                atol=ATOL,
            )
        )(p)

    grad = jax.jit(jax.grad(lambda p: run(p)[..., 0].sum()))

    def grad_and_clear(p):
        g = grad(p)
        g.block_until_ready()
        problem.clear_checkpoints()
        return g

    return jax.jit(run), grad_and_clear


def diffrax_fns(m, B):
    t_eval = jnp.asarray(m["t_eval"])
    y0 = jnp.asarray(m["y0"])

    def one(p):
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(lambda t, y, args: m["rhs"](y, args, t)),
            m["diffrax_solver"](),
            t0=float(m["t_eval"][0]),
            t1=float(m["t_eval"][-1]),
            dt0=m["dt0"],
            y0=y0,
            args=p,
            saveat=diffrax.SaveAt(ts=t_eval),
            stepsize_controller=diffrax.PIDController(rtol=RTOL, atol=ATOL),
            max_steps=200_000,
        )
        return sol.ys

    return (
        jax.jit(lambda p: jax.vmap(one)(p)),
        jax.jit(jax.grad(lambda p: jax.vmap(one)(p)[..., 0].sum())),
    )


FNS = {"diffsol_jax": diffsol_jax_fns, "diffrax": diffrax_fns}


def time_cell(library, name, m, B):
    p = jnp.asarray(np.ascontiguousarray(m["params"](B)))
    run, grad = FNS[library](m, B)
    row = {"library": library, "model": name, "B": B}
    row["solve"] = timings(lambda: run(p).block_until_ready())
    try:
        row["grad"] = timings(lambda: grad(p).block_until_ready())
    except (RuntimeError, MemoryError, jax.errors.JaxRuntimeError) as e:
        row["grad"] = None
        row["grad_error"] = type(e).__name__
    return row


def check_cell(name, m, B):
    p = jnp.asarray(np.ascontiguousarray(m["params"](B)))
    ys = np.asarray(FNS["diffsol_jax"](m, B)[0](p))
    ys_dfx = np.asarray(FNS["diffrax"](m, B)[0](p))
    return {
        "model": name,
        "B": B,
        "ys_reldiff": float(np.max(np.abs(ys_dfx - ys)) / np.max(np.abs(ys))),
    }


def environment():
    import importlib.metadata as md

    def version(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    def git(*args):
        try:
            return subprocess.run(
                ["git", *args],
                cwd=Path(__file__).resolve().parent,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    cpu = platform.processor() or platform.machine()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    elif sys.platform == "darwin":
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()

    return {
        "date": time.strftime("%Y-%m-%d"),
        "cpu": cpu,
        "cpus": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "rtol": RTOL,
        "atol": ATOL,
        "versions": {p: version(p) for p in ("jax", "jaxlib", "diffrax")},
        "diffsol_jax_commit": git("rev-parse", "--short", "HEAD"),
        "diffsol_jax_dirty": bool(git("status", "--porcelain")),
    }


def markdown(rows, checks, all_models):
    def ms(cell):
        if cell is None:
            return "n/a"
        t = cell["median"] * 1e3
        out = f"{t:.0f}" if t >= 100 else f"{t:.3g}"
        # flag a cell whose spread is wide enough that the median means little
        if cell["median"] > 0 and cell["iqr"] / cell["median"] > 0.15:
            out += " *"
        return out

    def faster(a, b):
        """Which of diffsol-jax (`a`) and diffrax (`b`) won, and by how much."""
        if a is None or b is None or 0 in (a["median"], b["median"]):
            return "n/a"
        r = b["median"] / a["median"]
        if 0.9 < r < 1.1:
            return "~equal"
        return f"{r:.2g}x" if r > 1 else f"diffrax {1 / r:.2g}x"

    by = {(r["library"], r["model"], r["B"]): r for r in rows}
    seen = []
    for r in rows:
        if (r["model"], r["B"]) not in seen:
            seen.append((r["model"], r["B"]))

    out = [
        "| model | methods | B | solve | diffrax | faster | grad | diffrax | faster |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model, B in seen:
        j, d = by.get(("diffsol_jax", model, B)), by.get(("diffrax", model, B))
        if j is None or d is None:
            continue
        m = all_models[model]
        out.append(
            f"| {m['label']} | {m['methods']} | {B} | {ms(j['solve'])} | {ms(d['solve'])} "
            f"| {faster(j['solve'], d['solve'])} | {ms(j['grad'])} | {ms(d['grad'])} "
            f"| {faster(j['grad'], d['grad'])} |"
        )
    out.append("")
    out.append("Agreement of the two solutions, relative to the scale of the solution:")
    out.append("")
    for c in checks:
        out.append(f"- {all_models[c['model']]['label']}: {c['ys_reldiff']:.1e}")
    return "\n".join(out)


def report(data, all_models):
    env = data["environment"]
    print(markdown(data["timings"], data["checks"], all_models))
    print()
    print(f"{env['cpu']}, {env['cpus']} CPUs, {env['platform']}")
    print(
        f"{env['date']}, diffsol-jax {env['diffsol_jax_commit']}, "
        f"jax {env['versions']['jax']}, diffrax {env['versions']['diffrax']}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cell",
        nargs=3,
        metavar=("KIND", "MODEL", "B"),
        help="run one cell and print its JSON: KIND is a library name, or 'check'",
    )
    ap.add_argument("--models", default="robertson,lotka_volterra,oscillators")
    ap.add_argument("--lanes", default="1,64,1024")
    ap.add_argument("--oscillators", default="4,32", help="the values of N")
    ap.add_argument(
        "--check-at", type=int, default=64, help="the B to check accuracy at"
    )
    ap.add_argument("--out", default="bench/results.json")
    ap.add_argument(
        "--render",
        metavar="RESULTS_JSON",
        help="print the table from a previous run instead of measuring again",
    )
    args = ap.parse_args()

    sizes = [int(x) for x in args.oscillators.split(",")]
    all_models = models(sizes)

    if args.render:
        report(json.loads(Path(args.render).read_text()), all_models)
        return

    if args.cell:
        kind, name, B = args.cell[0], args.cell[1], int(args.cell[2])
        m = all_models[name]
        row = check_cell(name, m, B) if kind == "check" else time_cell(kind, name, m, B)
        print(json.dumps(row))
        return

    names = []
    for name in args.models.split(","):
        names += (
            [f"oscillators_{n}" for n in sizes] if name == "oscillators" else [name]
        )
    lanes = [int(x) for x in args.lanes.split(",")]

    cells = [("check", n, args.check_at) for n in names]
    for name in names:
        for B in lanes:
            for library in FNS:
                cells.append((library, name, B))

    rows, checks = [], []
    for kind, name, B in cells:
        label = f"{kind} {name} B={B}"
        print(f"{label:48s}", end="", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, "--cell", kind, name, str(B)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            tail = proc.stderr.strip().splitlines()
            print(f"failed: {tail[-1] if tail else proc.returncode}")
            continue
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        (checks if kind == "check" else rows).append(row)
        if kind == "check":
            print(f"rel diff {row['ys_reldiff']:.1e}")
        else:
            g = "n/a" if row["grad"] is None else f"{row['grad']['median'] * 1e3:.3g}"
            print(f"solve {row['solve']['median'] * 1e3:8.3g} ms   grad {g:>8} ms")

    data = {"environment": environment(), "timings": rows, "checks": checks}
    Path(args.out).write_text(json.dumps(data, indent=2))
    print(f"\nwrote {args.out}\n")
    report(data, all_models)


if __name__ == "__main__":
    main()
