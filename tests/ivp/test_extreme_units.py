"""Unknowns written in extreme units: the elimination that sets the boundary rows apart loses digits of some right-hand
sides, the adjoint ones most, and its check solves do not see it. Such groups are probed, take the elimination that does better,
and the user is told what is left. Oracle: the same linear system solved with 40 digits (mpmath)."""
import warnings

import mpmath
import numpy as np
import pytest
import scipy.sparse as sp

import conatus as cn
from conatus.errors import CorrectnessWarning
from conatus.runtime import BorderedBandedBatch
from conatus.runtime.banded import PROBE_LIMIT, PROBE_WARNED, SPREAD_LIMIT, DeviceAccuracy, Probed, Said, warn_probed, worst_text
from conatus.timestep import spread_probe
from conatus.timestep.equation_spread import equation_spread

BOX = dict(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1))


def system_of(model, N):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CorrectnessWarning)
        return model.simulate(N, scheme="RK222", dt=1e-3).solver.system


def system(model, N):
    return system_of(model, (6, N))


def cahn(unit, N=32):
    m = cn.Model(cn.Box(**BOX))
    m.scalar("c")
    m.scalar("w")
    m.equations(f"dt(c) - {unit!r}*lap(w) = 0", f"w + {20 / unit!r}*lap(c) = 0")
    m.at("walls", "dz(c) = 0", "dz(w) = 0")
    return system(m, N)


def stratified(heat, pressure, N, N2, nu, kappa):
    m = cn.Model(cn.Box(**BOX))
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.equations(f"dt(u) - {nu!r}*lap(u) + {pressure!r}*grad(p) - {heat!r}*T*ez = 0", "div(u) = 0",
                f"dt(T) - {kappa!r}*lap(T) + {N2 / heat!r}*u@ez = 0")
    m.at("walls", u=0, T=0)
    return system(m, N)


def chain(units, coupling, kappa, N):
    m, n = cn.Model(cn.Box(**BOX)), len(units)
    for k in range(n):
        m.scalar(f"a{k}")
    m.equations(*[f"dt(a{k}) - {kappa!r}*lap(a{k})"
                  + (f" - {coupling * units[k] / units[k + 1]!r}*a{k + 1}" if k < n - 1 else "") + " = 0" for k in range(n)])
    m.at("walls", **{f"a{k}": 0 for k in range(n)})
    return system(m, N)


def balance(A):
    """Row and column factors, powers of two: every row and column of largest entry near 1."""
    A = abs(A)
    d, c = np.ones(len(A)), np.ones(len(A))
    for _ in range(40):
        d /= np.sqrt((A * d[:, None] * c).max(1))
        c /= np.sqrt((A * d[:, None] * c).max(0))
    return np.exp2(np.rint(np.log2(d))), np.exp2(np.rint(np.log2(c)))


def exact(A, b):
    with mpmath.workdps(40):
        return np.array([float(x) for x in mpmath.lu_solve(mpmath.matrix(A.tolist()), mpmath.matrix(b.tolist()))])


@pytest.mark.parametrize("make, b, slot, transpose, bar", [
    (lambda: cahn(1e-9), 9.079e-6, 0, False, 1e-6),
    (lambda: stratified(1e-7, 1e9, 16, 1e3, 0.1, 1.0), 0.25, 0, True, 1e-6)], ids=["plain", "adjoint"])
def test_extreme_units_keep_their_digits(make, b, slot, transpose, bar):
    y = make()
    s = y.slots[slot]
    at = slice(s.offset, s.offset + s.size)
    A = (s.M + b * s.L).toarray()
    A = A.T if transpose else A
    d, c = balance(A)
    rng, worst = np.random.default_rng(3), 0.0
    for draw in range(4):
        x0 = c * rng.standard_normal(s.size) / (1 + 20 * np.arange(s.size) / s.size)**(4 * (draw % 2))
        rhs = np.zeros(y.n)
        rhs[at] = A @ x0
        x = exact(A, rhs[at])
        got = (y.solve_transpose if transpose else y.solve)(1.0, b, rhs)[at]
        worst = max(worst, np.max(abs(got - x) / c) / np.max(abs(x) / c))
    assert worst < bar
    assert any(p.moved for g in y._factors.values() for f in g for p in f.probed)
    assert "very different sizes" in y.explain() and "units that bring them to similar sizes" in y.explain()


def test_an_adjoint_that_row_pivoting_loses_is_told():
    """The check solves give this group to row pivoting, which loses all the digits of an adjoint solve."""
    y, b = chain([1e-9, 1e-7, 1e-9, 1e8, 1e4], 1.0, 1.0, 16), 1.0
    s = y.slots[1]
    at = slice(s.offset, s.offset + s.size)
    A = (s.M + b * s.L).toarray().T
    d, c = balance(A)
    rng, off, dense = np.random.default_rng(3), 0.0, 0.0
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        for draw in range(4):
            rhs = np.zeros(y.n)
            rhs[at] = A @ (c * rng.standard_normal(s.size) / (1 + 20 * np.arange(s.size) / s.size)**(4 * (draw % 2)))
            x = exact(A, rhs[at])
            size = np.max(abs(x) / c)
            off = max(off, np.max(abs(y.solve_transpose(1.0, b, rhs)[at] - x) / c) / size)
            z = c * np.linalg.solve(A * d[:, None] * c, d * rhs[at])
            dense = max(dense, np.max(abs(z - x) / c) / size)
    assert any(p.checked and not p.moved for g in y._factors.values() for f in g for p in f.probed)
    assert dense < 1e-6                                 # the digits are there
    told = sum("adjoint (transposed) solves" in str(w.message) and "may lose digits" in str(w.message) for w in heard)
    assert told == (off > PROBE_WARNED), f"off by {off:.1e}"


@pytest.mark.parametrize("N", [32, 512])
def test_fine_grids_and_small_steps_are_not_extreme(N):
    y = stratified(1.0, 1.0, N, 1.0, 1.0, 1.0)
    assert y.spreads().max() < SPREAD_LIMIT - 1
    assert not any(f.probed for f in y.factor(1.0, 1e-6))


@pytest.mark.parametrize("geometry, wall, N", [
    (cn.Annulus(1, 2), "walls", (4, 16)), (cn.Disk(1), "wall", (4, 16)), (cn.Shell(1, 2), "walls", (4, 3, 16)),
    (cn.Ball(1), "wall", (4, 3, 16))], ids=["annulus", "disk", "shell", "ball"])
def test_spread_of_curved_geometries_follows_the_unit(geometry, wall, N):
    """With every unit 1 the groups keep the bordered elimination and nothing is said, probed or not."""
    found = []
    for unit in (1.0, 1e-9):
        m = cn.Model(geometry)
        m.velocity("u")
        m.pressure("p")
        m.scalar("T")
        m.equations("dt(u) - lap(u) + grad(p) = 0", "div(u) = 0", f"dt(T) - lap(T) + {1 / unit!r}*div(u) = 0")
        m.at(wall, u=0, T=0)
        found.append(system_of(m, N))
    ordinary, extreme = (float(y.spreads().max()) for y in found)
    assert extreme > SPREAD_LIMIT and extreme > ordinary + 4
    y = found[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        for b in (1e-6, 1e-3, 1.0):
            assert not any(p.moved for f in y.factor(1.0, b) for p in getattr(f, "batch", f).probed)
            y.solve_transpose(1.0, b, np.zeros(y.n))


def test_spread_is_the_least_over_the_step_of_the_fit():
    M, L = np.diag([1.0, 0, 3e4, 0]), np.array([[2.0, 5e7, 0, 0], [3, 0, 0, 0], [0, 4e-3, 1, 0], [0, 0, 0, 1]])
    equation, unknown = np.array([0, 1, 2, 2]), np.array([0, 1, 2, 2])
    least = np.inf
    for s in 2.0**np.arange(-70, 71):
        A = np.zeros((3, 3))
        np.maximum.at(A, (equation[:, None], unknown[None]), np.maximum(M, s * L))
        i, j = np.nonzero(A)
        E = np.zeros((len(i), 6))
        E[np.arange(len(i)), i] = E[np.arange(len(i)), 3 + j] = 1
        least = min(least, np.ptp(np.linalg.lstsq(E, -np.log10(A[i, j]), rcond=None)[0][:3]))
    two = [sp.block_diag([X, 7 * X, np.zeros((4, 4))], format="csr") for X in (M, L)]          # a factor on a group changes nothing
    got = equation_spread(*two, np.repeat([0, 1, 2], 4), np.tile(equation, 3), np.tile(unknown, 3), 10)
    assert np.allclose(got, [least - 1, least - 1, -1], rtol=0, atol=1e-10)


class _Wrong:
    """A batch whose C++ factors give answers off by ``off`` (relative), plain and transposed, until a system is given ``whole``."""

    def __init__(self, monkeypatch, off, whole_off):
        rng = np.random.default_rng(0)
        i, j = np.indices((40, 40))
        self.A = sp.csr_matrix(rng.standard_normal((40, 40)) * ((abs(i - j) < 4) | (i < 3)) + 8 * np.eye(40))
        self.batch = BorderedBandedBatch([self.A, self.A], range(3), judge=False)
        real, self.whole = BorderedBandedBatch.factorise, []

        def factorise(batch, mats, whole=()):
            self.whole.append(list(map(bool, whole)))
            return real(batch, mats, whole)

        def solve(b, transpose=False):
            x = np.stack([np.linalg.solve(self.A.T.toarray() if transpose else self.A.toarray(), r) for r in b])
            for k, v in enumerate(self.batch.verdicts):
                x[k] *= 1 + (whole_off if v.pivoted else off)[int(transpose)]
            return x
        monkeypatch.setattr(BorderedBandedBatch, "factorise", factorise)
        monkeypatch.setattr(self.batch, "solve", solve)


@pytest.mark.parametrize("off, whole_off, moved, factorised", [
    ((1e-10, 1e-10), (0, 0), False, 0), ((0, 1e-5), (0, 1e-9), True, 1), ((1e-5, 0), (1e-3, 0), False, 1)],
    ids=["probe small", "pivoting better", "pivoting worse"])
def test_the_elimination_of_smaller_probe_error_is_kept(monkeypatch, off, whole_off, moved, factorised):
    w = _Wrong(monkeypatch, off, whole_off)
    spread_probe.settle(w.batch, [w.A, w.A], [SPREAD_LIMIT - 0.1, SPREAD_LIMIT])          # only the second one is looked at
    (p,) = w.batch.probed
    assert p.moved is moved and p.label == "1" and len(w.whole) == factorised
    assert [v.pivoted for v in w.batch.verdicts] == [False, moved]
    assert (p.plain, p.transposed) == pytest.approx(whole_off if moved else off, rel=1e-3, abs=1e-13)
    assert (p.bordered_plain, p.bordered_transposed) == pytest.approx(off, rel=1e-3, abs=1e-13)


def test_a_group_already_pivoted_is_told_and_keeps_its_elimination(monkeypatch):
    w = _Wrong(monkeypatch, (0, 0), (1e-9, 1e-3))
    w.batch.factors = w.batch.factorise([w.A, w.A], [True, True])            # as after a failed check solve
    before = w.batch.factors
    spread_probe.settle(w.batch, [w.A, w.A], [SPREAD_LIMIT - 0.1, SPREAD_LIMIT])
    (p,) = w.batch.probed
    assert w.batch.factors is before and len(w.whole) == 1
    assert p.checked and not p.moved and p.label == "1" and p.transposed == pytest.approx(1e-3, rel=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_probed([p], 2, Said(), adjoint=False)
        warn_probed([p], 2, Said(), adjoint=True, gpu=True)                  # measured with an elimination that the GPU lacks
    with pytest.warns(CorrectnessWarning, match="adjoint .transposed. solves: 1 of 2"):
        warn_probed([p], 2, Said(), adjoint=True)


def test_the_pivoted_factors_solve_the_system_and_the_default_is_the_bordered_one(monkeypatch):
    w = _Wrong(monkeypatch, (0, 0), (0, 0))
    f = BorderedBandedBatch([w.A, w.A], range(3), judge=False)
    f.factors = f.factorise([w.A, w.A], [False, True])
    assert [v.pivoted for v in f.verdicts] == [False, True]
    b = np.random.default_rng(1).standard_normal(40)
    for T in (False, True):
        x = np.linalg.solve(w.A.T.toarray() if T else w.A.toarray(), b)
        assert np.allclose(f.solve(np.stack([b, b]), transpose=T), x, rtol=0, atol=1e-12)


def probed(plain, transposed, label="k=1"):
    return Probed(label, 6.0, False, plain, transposed, 10 * plain, 10 * transposed)


def test_one_warning_per_solver_and_direction_for_one_estimate():
    many = [probed(2 * PROBE_WARNED, 0.0, "k=1"), probed(5 * PROBE_WARNED, 0.0, "k=2"), probed(0.0, 3 * PROBE_WARNED, "k=3")]
    said = Said()
    with pytest.warns(CorrectnessWarning) as heard:
        for _ in range(3):
            warn_probed(many, 7, said, adjoint=False)
    assert len(heard) == 1
    text = str(heard[0].message)
    assert f"Estimated error: {5 * PROBE_WARNED:.0e}" in text and "an estimate" in text
    assert "units far apart" in text and "Lengths far apart" in text and "does not always remove it" in text
    assert "2 of 7" in text and "may lose digits" in text and "k=2" in text and "Adjoint solves are the most exposed" in text
    with pytest.warns(CorrectnessWarning, match=r"adjoint \(transposed\) solves: 1 of 7 .*k=3") as heard:
        for _ in range(3):
            warn_probed(many, 7, said, adjoint=True)
    assert len(heard) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_probed([probed(PROBE_LIMIT, PROBE_LIMIT)], 7, Said(), adjoint=False)


def test_an_estimate_ten_times_larger_is_told_again():
    """Up to 0.5.3's review the first warning was the last: 1e-7 at a small step, then nothing at 0.5."""
    def heard(errors, adjoint=False):
        said, out = Said(), []
        for k, e in enumerate(errors):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                warn_probed([probed(0.0, e) if adjoint else probed(e, 0.0)], 7, said, adjoint)
            out += [k] * len(w)
        return out
    for adjoint in (False, True):
        assert heard([1.1e-7, 5e-7, 1e-6, 0.5, 0.9, 200.0, np.inf, np.inf], adjoint) == [0, 3]
        assert heard([1.1e-7, 0.5], adjoint) == [0, 1]
        assert heard([0.5, 1e-7, 0.5], adjoint) == [0]
        slow = heard(np.geomspace(1e-9, 1e3, 5000), adjoint)              # a long run whose step drifts
        assert 6 <= len(slow) <= 7


def test_a_run_whose_step_grows_is_told_when_its_digits_go():
    y, heard = stratified(1e-9, 1e9, 16, 1e5, 1e-3, 1e-3), []
    for b in (1e-7, 1e-6, 1.1e-6, 1e-4, 1.1e-4):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            y.factor(1.0, b)
        heard.append(sum("may lose digits" in str(q.message) for q in w))
    assert heard == [0, 1, 0, 1, 0]                                          # estimates near 3e-7, then above 0.5
    assert max(p.plain for f in y.factor(1.0, 1e-4) for p in f.probed) > 0.5
    y.factor(1.0, 1e-7)
    assert "Largest estimates" in y.explain() and "e+00 in a solve" in y.explain()       # not those of the last step


def test_explain_gives_the_largest_estimate_and_its_step():
    said = Said()
    for b, plain, transposed in ((1e-3, 2e-7, 1e-6), (2e-3, 3e-2, 0.0), (4e-3, 5e-4, 4e-1), (8e-3, 0.0, 0.0)):
        said.note([probed(plain, transposed, f"b={b}"), probed(0.0, 0.0)], (2.0, 2 * b))
    text = worst_text(said)
    assert "3e-02 in a solve, in group [b=0.002]" in text and "= 0.002" in text
    assert "4e-01 in a transposed solve, in group [b=0.004]" in text and "= 0.004" in text
    assert worst_text(Said()) == ""


def test_a_larger_error_already_told_is_not_told_twice():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_probed([probed(1e-5, 0.0)], 7, Said(1e-4), adjoint=False)
    for said, adjoint in ((Said(1e-6), False), (Said(1e-4), True)):
        with pytest.warns(CorrectnessWarning, match="may lose digits"):
            warn_probed([probed(1e-5, 1e-5)], 7, said, adjoint)


def test_a_bad_adjoint_is_told_when_an_adjoint_is_asked(monkeypatch):
    y = stratified(1.0, 1.0, 16, 1.0, 1.0, 1.0)

    def settle(batch, mats, spreads, *a):
        batch.probed = [probed(0.0, 1e-3)]
    monkeypatch.setattr("conatus.timestep.system.settle", settle)
    b = np.zeros(y.n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y.solve(1.0, 0.25, b)
    with pytest.warns(CorrectnessWarning, match="adjoint") as heard:
        y.solve_transpose(1.0, 0.25, b)
        y.solve_transpose(1.0, 0.125, b)
    assert len(heard) == 1


@pytest.mark.parametrize("domain", ["box", "shell"])
def test_the_gradient_of_nlop_warns_as_an_adjoint(monkeypatch, domain):
    """Its implicit solves are those of the flow map; the factors of the energy (R of W = R^T R) are not implicit solves."""
    if domain == "box":
        m, N, fields = cn.Model(cn.Box(**BOX)), (6, 12), ("u", "w")
        m.scalar("u")
        m.scalar("w")
        m.equations("dt(u) - lap(u) + w = 0", "dt(w) - lap(w) = 0")
        m.at("walls", u=0, w=0)
    else:
        m, N, fields = cn.Model(cn.Shell(1, 2)), (4, 3, 8), ("u",)
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) - lap(u) + grad(p) = 0", "div(u) = 0")
        m.at("walls", u=0)
    nl = m.simulate(N, scheme="RK222", dt=1e-3).nlop(T=2e-3, E0=1e-4, fields=fields)

    def settle(batch, mats, spreads, *a):
        batch.probed = [probed(0.0, 1e-3)]
    for where in ("system", "polar"):
        monkeypatch.setattr(f"conatus.timestep.{where}.settle", settle)
    nl.fm.solver.system._factors.clear()
    u0 = 1e-2 * np.random.default_rng(0).standard_normal(nl.fm.n)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        nl.J(u0)
    assert not any("may lose digits" in str(w.message) for w in heard)
    with pytest.warns(CorrectnessWarning, match="adjoint .transposed. solves") as heard:
        nl.gradient(u0)
    assert sum("adjoint (transposed)" in str(w.message) for w in heard) == 1


def test_the_gpu_is_told_of_the_bordered_elimination():
    d = DeviceAccuracy()
    with pytest.warns(CorrectnessWarning, match="on the GPU: 1 of 4 .*backend='cpu'") as heard:
        d.tell_probed([probed(PROBE_WARNED / 2, 0.0)], 4)            # ten times more on the GPU than with the elimination kept
        d.tell_probed([probed(PROBE_WARNED / 2, 0.0)], 4)
        d.tell_probed(adjoint=True)
    assert len(heard) == 1 and "k=1" in d.explain()
