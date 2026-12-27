"""One long run of the library beside the dense reference."""
from __future__ import annotations

import warnings

import numpy as np

from longrun_cases import simulation
from longrun_dense import blocks


def rough(solver, parts, seed=1):
    """Noise in every coefficient that has a time derivative, projected on the conditions."""
    rng = np.random.default_rng(seed)
    x = np.zeros(solver.system.n, solver.system.dtype)
    for b in parts:
        x[b.index[b.y]] = rng.standard_normal(int(b.y.sum()))
    real = getattr(solver, "_m0proj", None)                  # curvilinear: the mean is a real field
    x = x if real is None else np.asarray(real.apply(x))
    for b in parts:
        if b.X is not None:
            x[b.index] = b.full(b.project(x[b.index[b.y]]))
    return x


def compare(name, scheme, nu, dt, N=32, marks=(10, 100, 1000), double=False):
    """[(step, {unknown: relative difference}, growth of the library, growth of the reference)] and the
    message of the library if it stopped. The pressure is measured against nu times the largest velocity
    coefficient at least: it vanishes in a decaying flow between stress-free walls. ``double``: the dense
    march in double precision takes the place of the library."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver, left = simulation(name, nu, N, scheme, dt)
        parts = blocks(solver, left)
        x = rough(solver, parts)
        solver.set_state({})
        solver.X = x.copy()
        parts = [b for b in parts if b.X is not None]
        refs = [b.march(x[b.index[b.y]], scheme, dt, marks) for b in parts]
        plain = [b.march_double(x[b.index], scheme, dt, marks) for b in parts] if double else []
        moving = np.concatenate([b.index[b.y] for b in parts])
        start = np.abs(x[moving]).max()
        out, n, stop = [], 0, ""
        for i, mark in enumerate(marks):
            try:
                if not double:
                    solver.run(steps=mark - n)
            except Exception as e:  # noqa: BLE001 -- the message is the result
                stop = f"{type(e).__name__} at step {solver.iteration}: {str(e).splitlines()[0][:160]}"
                break
            n, X = mark, np.asarray(solver.X)
            if double:
                X = np.zeros_like(X)
                for b, r in zip(parts, plain, strict=True):
                    X[b.index] = r[i]
            ref = np.zeros_like(X)
            for b, r in zip(parts, refs, strict=True):
                ref[b.index[b.y]], ref[b.index[~b.y]] = r[i]
            err, names = {}, np.concatenate([b.names for b in parts])
            index = np.concatenate([b.index for b in parts])
            for v in sorted(v for v in set(names) if not v.startswith("tau")):    # taus: often rounding only
                j = index[names == v]
                least = nu * np.abs(ref[moving]).max() if v == "p" else 1e-300
                err[v] = float(np.abs(X[j] - ref[j]).max() / max(np.abs(ref[j]).max(), least))
            size = [float(np.abs(v[moving]).max() / start) for v in (X, ref)]
            out.append((mark, err, *size))
    return out, stop
