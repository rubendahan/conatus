"""Tier 0, D0.7: the matrices M, L and the right-hand side that a native model steps with, against dense ones
built from the equations written by hand (``matref``: NumPy and SciPy, nothing of conatus).

* ``test_the_discrete_problem``: same polynomials, same products (cut at N, or whole where the coefficient of the
  highest derivative varies), same taus. Which products are cut is a choice of the library that this test follows;
  that the choice is right is proved by ``test_the_continuous_problem``, contrasts of 1e4 included. The rows of
  [L M F] of one wavenumber span the same space as those of the reference, whatever their order and scale:
  no term is lost, added or misplaced, resolved or not. Then the solution of (L + s M) x = F at complex s,
  and the finite eigenvalues.
* ``test_the_continuous_problem``: no tau in the reference, more equations than unknowns. The
  solution of (L + s M) x = F is that of the equations with their conditions, and so are the slowest
  eigenvalues and every growing one: a choice of taus that brings a false mode is seen here only.

A fault of the library that is still open is a strict expected failure: its correction removes the line of OPEN."""
from __future__ import annotations

import functools
import re
import warnings
from dataclasses import replace

import numpy as np
import pytest

import conatus as cn
from conatus.errors import BoundaryConditionError
from matcases import CASES, HEAT, LX, NU, TIME, VALUES, bell, harmonic, hat, lap, scalars, second, strong
from matref import Reference, finite_rates, outside, real_pair, scaled_solve
from matwalls import WALLS, bottom

#: Set before the first run. ROWS: part of a row that the other side does not have (double precision, N = 16).
#: SAME: rates of the two discrete problems, relative to 1 + |rate|. DIP: smallest singular value at an
#: eigenvalue over that at 1 % from it, that is an eigenvalue right to 1e-6.
ROWS, SAME, DIP = 1e-8, 1e-6, 1e-4
#: The least squares of the reference: above, the reference itself is not resolved.
RESOLVED = 1e-9
SMALL = 16                                    # modes along the axis, discrete comparison
#: Modes of the reference without taus. Twice as many on a disk or a ball, where parity keeps every other one:
#: with 40 the fourth rate of the disk with a variable diffusivity (m = 4, -267.7060098) was 2e-7 off.
FINE, FINE_EVEN_OR_ODD = 40, 64
#: Faults of the library that are still open, in plain words: its correction removes the line.
OPEN = {}


def fault(name):
    """Key in OPEN of the fault that makes the continuous problem of this case fail, or None."""
    if name.startswith("contrast") and any(form in name for form in ("flux form", "by direction", "full viscous")):
        return "variable diffusivity"
    return None


def row(name):
    """The case, a strict expected failure while its fault is open."""
    key = fault(name)
    return pytest.param(name, marks=[pytest.mark.xfail(strict=True, reason=f"{key}: {OPEN[key]}")] if key in OPEN else [])


class Library:
    """The system of a native model, as its solver steps it: one dense block for each group."""

    def __init__(self, case, N, model=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.sim = (model or case.model)().simulate(case.size(N), scheme="SBDF2", dt=1e-3)
            self.solver = self.sim.solver
            self.system = self.solver.system
            self.F = np.asarray(self.solver.F(np.zeros(self.system.n, self.system.dtype), TIME)).copy()

    def answer(self, s):
        """{unknown: values on the grid} of the solution of (L + s M) x = F, s real."""
        x = np.zeros(self.system.n, self.system.dtype)
        for slot in self.system.slots:
            i = np.arange(slot.offset, slot.offset + slot.size)
            if self.F[i].any():
                x[i] = scaled_solve(slot.L.toarray() + s * slot.M.toarray(), self.F[i])
        self.solver.set_state({})
        self.solver.X = x
        return {v.name: np.asarray(self.sim.grid(v.name)) for v in self.system.variables
                if not v.name.startswith("tau_")}

    def block(self, columns, rest=()):
        """Rows of L, M and F that hold the columns, and only them."""
        L, M = self.system.L.tocsr().copy(), self.system.M.tocsr().copy()
        both = abs(L) + abs(M)
        both.eliminate_zeros()
        rows = np.nonzero(np.diff(both[:, columns].tocsr().indptr))[0]
        others = np.setdiff1d(both[rows].tocoo().col, columns)
        assert not len(others), f"columns {others[:5]} of another group or unknown in these rows"
        return L[rows][:, columns].toarray(), M[rows][:, columns].toarray(), self.F[rows]

    @functools.cached_property
    def places(self):
        """{unknown: array of its coefficients, each holding its place in the state vector}."""
        numbers = self.system.scatter(np.arange(1, self.system.n + 1).astype(self.system.dtype))
        return {v.name: np.rint(np.real(a)).astype(int) - 1
                for v, a in zip(self.system.variables, numbers, strict=True)}


def place_of(case, name):
    """(unknown of the model, component or None) of a name of the reference."""
    for u, parts in case.fields.items():
        if name in parts:
            return u, parts.index(name) if len(parts) > 1 else None
    return (name[:-1], "xz".index(name[-1])) if name.startswith("tau_u") else (name, None)


def discrete(case, n, shift=0, model=None):
    """((L, M, F) of the library, of the reference, columns of the unknowns), real, the columns in the
    same order: amplitude c + i s of the pair c cos(k x) - s sin(k x), all c, then all s."""
    lib = Library(case, SMALL, model)
    extra = [t for t in case.taus if n == 0 or t != "tau_p"]
    ref = Reference(case.write(n), case.unknowns, case.axis, SMALL, extra, taus=True, shift=shift, whole=case.whole)
    columns = []
    for part in range(1 if n == 0 else 2):
        for name in [*case.unknowns, *extra]:
            u, c = place_of(case, name)
            a = lib.places[u] if c is None else lib.places[u][c]
            columns.append(a.reshape(a.shape[0], -1)[2 * n + part])
    columns = np.concatenate(columns)
    assert (columns >= 0).all() and len(np.unique(columns)) == len(columns)
    if n == 0:
        assert not (ref.L.imag.any() or ref.M.imag.any() or np.abs(ref.F.imag).max() > 1e-13)
        mine = ref.L.real, ref.M.real, ref.F.real
    else:
        mine = real_pair(ref.L), real_pair(ref.M), np.concatenate([ref.F.real, ref.F.imag])
    names = np.array(sum(([name] * len(ref.columns(name)) for name in [*case.unknowns, *extra]), []) * (2 if n else 1))
    return lib.block(columns), mine, names


def compare_discrete(case, n, **fault):
    """What differs, as text; empty when nothing does."""
    theirs, mine, names = discrete(case, n, **fault)
    if theirs[0].shape != mine[0].shape or len(mine[0]) != len(names):
        return [f"shape {theirs[0].shape}, expected {mine[0].shape}"]
    out = []
    A, B = (np.hstack([L, M, F[:, None]]) for L, M, F in (theirs, mine))
    lost, added = outside(B, A), outside(A, B)
    if not lost.max() < ROWS:
        i = int(lost.argmax()) % (len(B) // (2 if n else 1))
        where = f"equation {i // SMALL}, T_{i % SMALL}" if i < SMALL * len(case.unknowns) else "a condition"
        out.append(f"row of the reference ({where}) that the library does not have: {lost.max():.1e}")
    if not added.max() < ROWS:
        out.append(f"row of the library that is not in the equations: {added.max():.1e}")
    fields = np.isin(names, case.unknowns)
    for s in (1 + 2j, 40j, 500.0):
        x, y = (scaled_solve(L + s * M, F.astype(complex))[fields] for L, M, F in (theirs, mine))
        for v in case.unknowns:
            j = names[fields] == v
            e = np.abs(x[j] - y[j]).max() / max(np.abs(y[j]).max(), 1e-12 * np.abs(y).max(), 1e-300)
            if not e < case.bar and np.abs(y).max() > 0:
                out.append(f"s = {s}: {v} off by {e:.1e}")
    a, b = (finite_rates(L, M)[:6] for L, M, _ in (theirs, mine))
    e = max(np.min(np.abs(w - other) / (1 + abs(w))) for these, other in ((a[:4], b), (b[:4], a)) for w in these)
    if not e < SAME:
        out.append(f"rates off by {e:.1e}: {np.round(a[:4], 6)}, expected {np.round(b[:4], 6)}")
    return out


def compare_continuous(case, model=None):
    lib, out = Library(case, case.N, model), []
    fine = case.fine or (FINE_EVEN_OR_ODD if case.parity else FINE)
    refs = {n: Reference(case.write(n), case.unknowns, case.axis, fine,
                         parity=case.parity and case.parity(n)) for n in case.modes}
    for s in (1.0, 40.0):
        solved = {n: r.solve(s) for n, r in refs.items()}
        worst = max(e for _, e in solved.values())
        assert worst < RESOLVED, f"the reference is not resolved at s = {s}: {worst:.1e}"
        exact = case.on_grid({n: functools.partial(refs[n].values, x) for n, (x, _) in solved.items()}, lib.sim)
        for v, g in lib.answer(s).items():
            e = np.abs(g - exact[v]).max() / np.abs(exact[v]).max()
            if not e < case.bar:
                out.append(f"s = {s:g}: {v} off by {e:.1e}")
    if not case.rates:
        return out
    for n, ref in refs.items():
        seen = 0
        for slot in lib.system.slots:
            k = float(re.findall(r"=\s*([-\d.eE+]+)", slot.label)[-1])
            if abs(k - case.wavenumber(n)) > 1e-4 * (1 + abs(k)):
                continue
            w = finite_rates(slot.L.toarray(), slot.M.toarray())
            grows = w[(w.real > 1e-6 * (1 + np.abs(w))) & (np.abs(w) < case.ceiling)]
            for rate in [*w[:case.slowest], *grows[np.argsort(-grows.real)][:4]]:
                seen += 1
                d = ref.dip(rate)
                if len(case.across) == 1 and np.isrealobj(slot.L.data) and k:     # a real block holds exp(-i k x) too
                    d = min(d, ref.dip(np.conj(rate)))
                if not d < DIP:
                    out.append(f"{slot.label}: {rate:.6g} is not a rate of the equations (dip {d:.1e})")
        assert seen, f"no group for the mode {n}: {[slot.label for slot in lib.system.slots][:4]}"
    return out


@pytest.mark.parametrize("name, n", [(c.name, n) for c in CASES.values() if c.taus for n in c.modes])
def test_the_discrete_problem(name, n):
    wrong = compare_discrete(CASES[name], n)
    assert not wrong, f"{name}, mode {n}: " + "; ".join(wrong)


@pytest.mark.parametrize("name", [row(c) for c in CASES])
def test_the_continuous_problem(name):
    wrong = compare_continuous(CASES[name])
    assert not wrong, f"{name}: " + "; ".join(wrong[:6])


def test_the_surface_of_a_sphere():
    """No wall and no tau: q = f / (s + nu l (l + 1) / radius^2) for each degree."""
    radius, degrees = 1.3, (0, 1, 2)

    def model():
        m = cn.Model(cn.Sphere(radius), nu=NU)
        m.scalar("q")
        m.given(f=lambda phi, theta: sum(harmonic(d, phi, theta)[0] for d in degrees))
        m.equations(*HEAT)
        return m
    lib = Library(replace(CASES["heat, values"], across=(8,)), 8, model)
    phi, theta = (np.ravel(lib.sim.coordinate(c)) for c in ("phi", "theta"))
    for s in (1.0, 40.0):
        exact = sum(harmonic(d, phi[:, None], theta[None])[0] / (s + NU * d * (d + 1) / radius**2) for d in degrees)
        assert np.abs(lib.answer(s)["q"] - exact).max() < 1e-12


# ------------------------------------------------------------------------------ walls that are not flat
class Mapped:
    """The coupled system of a model on a mapped box."""

    def __init__(self, case, model=None, size=(24, 28)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.sim = (model or case.model)().simulate(size, scheme="SBDF2", dt=1e-3)
        self.F = np.asarray(self.sim._F(np.zeros_like(self.sim.X), TIME)).copy()
        self.x, self.z = (np.asarray(self.sim.coordinate(c)) for c in "xz")

    def answer(self, s):
        self.sim.X = np.asarray(scaled_solve((self.sim.L + s * self.sim.M).toarray(), self.F.astype(complex)))
        return {name: np.asarray(self.sim.grid(name)) for name in ("q", "u", "p") if name in self.sim.compiled.fields}


def compare_walls(case, model=None):
    lib, out = Mapped(case, model), []
    x = lib.x[:, 0] if lib.x.ndim == 2 else lib.x
    for s in (1.0, 40.0):
        exact, worst = case.solve(s, x, lib.z)
        assert worst < RESOLVED * 10, f"the reference is not resolved at s = {s}: {worst:.1e}"
        got = lib.answer(s)
        for v, parts in case.fields.items():
            e = np.array([exact[p] for p in parts])
            g = np.asarray(got[v]).reshape(e.shape)
            if v == case.gauge:                                # known up to a constant
                e, g = e - e.mean(), g - g.mean()
            d = np.abs(g - e).max() / np.abs(e).max()
            if not d < case.bar:
                out.append(f"s = {s:g}: {v} off by {d:.1e}")
    w = finite_rates(lib.sim.L.toarray(), lib.sim.M.toarray())
    grows = w[(w.real > 1e-6 * (1 + np.abs(w))) & (np.abs(w) < 1e6)]
    for rate in [*w[:4], *grows[np.argsort(-grows.real)][:4]]:
        d = case.dip(rate)
        if not d < DIP:
            out.append(f"{rate:.6g} is not a rate of the equations (dip {d:.1e})")
    return out


@pytest.mark.parametrize("name", list(WALLS))
def test_walls_that_are_not_flat(name):
    wrong = compare_walls(WALLS[name])
    assert not wrong, f"{name}: " + "; ".join(wrong)


def test_a_condition_on_two_unknowns_is_refused():
    """A condition holds one unknown in a native model: another one is an error, never a condition left out."""
    model = scalars("qw", ["dt(q) - nu*lap(q) = f", "dt(w) - nu*lap(w) = g"],
                    [("bottom", "q + 0.5*w = low"), ("bottom", "dz(q) - 2*dz(w) = 0"), ("top", "q = 0"), ("top", "w = 0")],
                    nu=NU)
    with pytest.raises(BoundaryConditionError):
        model().simulate((8, 16), scheme="SBDF2", dt=1e-3)


# ------------------------------------------------------------------------- faults planted on purpose
def test_a_lost_term_is_seen():
    case = CASES["transport"]
    lost = scalars("q", ["dt(q) - nu*lap(q) + c*dx(q) - d*dz(q) = f"], VALUES, nu=NU, c=0.8, d=0.45)
    assert any("reference" in w for w in compare_discrete(case, 1, model=lost))
    assert compare_continuous(case, model=lost)


def test_a_wrong_sign_in_a_condition_is_seen():
    case = CASES["heat, Robin"]
    ends = [("bottom", "q + 0.7*dz(q) = low"), ("top", "2*q + 0.4*dz(q) = high")]
    wrong = scalars("q", ["dt(q) - nu*lap(q) = f"], ends, nu=NU)
    assert any("a condition" in w for w in compare_discrete(case, 1, model=wrong))
    assert compare_continuous(case, model=wrong)


def test_a_tau_one_row_off_is_seen():
    """Not in the solutions, which are resolved: only in the rows and in the discrete problem."""
    for name in ("heat, values", "flow, still walls"):
        assert any("reference" in w for w in compare_discrete(CASES[name], 1, shift=1)), name


def test_a_small_wrong_coefficient_is_seen():
    """One part in 1e6 of the diffusivity."""
    case = CASES["heat, values"]
    near = replace(case, write=second(lambda q, k: q.dt() - NU * (1 + 1e-6) * lap(q, k)))
    assert compare_discrete(near, 1) and compare_continuous(near)


def test_a_wall_one_percent_off_is_seen():
    case = WALLS["both walls curved, values"]
    assert compare_walls(replace(case, conditions=[(lambda x: 0.99 * bottom(x), *case.conditions[0][1:]),
                                                   case.conditions[1]]))


def test_a_flux_without_the_slope_of_the_wall_is_seen():
    case = WALLS["both walls curved, flux"]
    wall, terms, data = case.conditions[0]
    assert compare_walls(replace(case, conditions=[(wall, terms[:1], data), case.conditions[1]]))


def test_a_lost_gradient_of_a_strong_diffusivity_is_seen():
    case = CASES["contrast 100, expanded, values"]
    a = strong(1e2)[0]["a"]
    lost = scalars("q", ["dt(q) - a*lap(q) = f"], VALUES, given={"a": a})
    assert compare_continuous(case, model=lost)


def test_data_read_at_another_time_are_seen():
    case = CASES["source that moves in time"]
    still = scalars("q", ["dt(q) - nu*lap(q) = f"], VALUES, nu=NU)
    assert compare_continuous(case, model=still)


def test_a_false_potential_on_the_line_is_seen():
    """The well wrong by one part in a thousand."""
    case = CASES["line, trapped, scale matched"]
    near = replace(case, write=lambda n: lambda pieces: planted_well(pieces, n))
    assert compare_continuous(near)


def planted_well(pieces, n):
    (o,) = pieces
    q, k = o("q"), 2 * np.pi * n / LX
    return ([(q.dt() - NU * lap(q, k) + 1.001 * NU * q.times(lambda z: z * z), hat(bell, n, LX))],
            [(q.at(-14.0), 0), (q.at(14.0), 0)])
