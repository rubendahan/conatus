"""The checks of an implicit solve read row and column factors computed at the time step rounded to a power of two: they must
decide as with the factors of the matrix itself, whatever the steps taken before. Oracle: NumPy's dense solve, and the
same system without neighbouring factors."""
import math

import numpy as np
import pytest
import scipy.sparse as sp

import conatus as cn
from conatus.runtime import BorderedBandedBatch
from conatus.runtime.banded import max_scaling, maxima_within, neighbour, unit_scalings

STEPS = (0.7072, 0.85, 1.0, 1.2, 1.4141)             # an octave around 1


def pencil(rng, weak=1.0, n=50, r=3):
    """M, L: L banded with r dense boundary rows, M diagonal in the bulk; one bulk column of size ``weak``."""
    i, j = np.indices((n, n))
    L = rng.standard_normal((n, n)) * ((abs(i - j) <= 4) | (i < r))
    L[range(r, n), range(r, n)] += 6
    M = np.diag(np.where(np.arange(n) < r, 0.0, 1.0 + rng.random(n)))
    for A in (M, L):
        A[r:, r + 20] *= weak
    return M, L, r


def test_steps_of_an_octave_share_one_pair():
    for a, b in ((1.0, 3e-5), (1.5, -2e-3), (-2.0, 1e7), (0.3, 0.3)):
        a0, b0, size = neighbour(a, b)
        assert a0 == 1 and math.log2(abs(b0)) == round(math.log2(abs(b0))) and size == abs(a)
        assert 2**-0.5 <= (b / a) / b0 <= 2**0.5
        assert neighbour(2 * a, 2 * b)[:2] == (a0, b0)
    assert neighbour(0.0, -3.0) == (0.0, 1.0, 3.0) and neighbour(2.0, 0.0) == (1.0, 0.0, 2.0)
    assert neighbour(1.0, 5e-324) is None and neighbour(0.0, 0.0) is None and neighbour(1.0, math.inf) is None


@pytest.mark.parametrize("weak", [1.0, 1e-6, 1e-9, 1e-14])
def test_same_decision_and_same_solution_as_with_the_factors_of_the_matrix(rng, weak):
    for _ in range(10):
        M, L, r = pencil(rng, weak)
        near = unit_scalings([sp.csr_matrix(M + L)], float)
        for t in STEPS:
            A = M + t * L
            fast, own = (BorderedBandedBatch([sp.csr_matrix(A)], range(r), scalings=s) for s in (near, None))
            assert own.n_rescaled == 1 and fast.n_pivoted == own.n_pivoted
            b = rng.standard_normal((1, len(A)))
            x, ref = fast.solve(b), np.linalg.solve(A, b[0])
            assert np.array_equal(x, own.solve(b))
            assert np.max(np.abs(x[0] - ref)) <= 1e-9 * np.max(np.abs(ref))
            if weak == 1.0:
                assert fast.n_rescaled == 0
            if weak == 1e-14:
                assert fast.n_pivoted == fast.n_rescaled == 1


def test_factors_that_no_longer_balance_the_matrix_are_not_read(rng):
    """The entries of one column cancel at t = 1.2: at t = 1 nothing shows it."""
    M, L, r = pencil(rng)
    j = r + 20
    L[r:, j] = np.where(np.arange(r, len(L)) == j, -M[j, j] / 1.2, 0.0)
    near = unit_scalings([sp.csr_matrix(M + L)], float)
    at = [BorderedBandedBatch([sp.csr_matrix(M + t * L)], range(r), scalings=near) for t in (1.0, 1.2 * (1 + 1e-13))]
    assert [f.n_rescaled for f in at] == [0, 1] and [f.n_pivoted for f in at] == [0, 1]


@pytest.mark.parametrize("dtype", [float, complex])
def test_largest_entries_of_a_sum(rng, dtype):
    M, L = (sp.random(40, 40, 0.1, random_state=rng, format="csr") + sp.eye(40, format="csr") for _ in "ab")
    M, L = (X.astype(dtype) * (1 + 2j if dtype is complex else 1) for X in (M, L))
    d, c = np.exp2(rng.integers(-3, 4, 40)), np.exp2(rng.integers(-3, 4, 40))
    A = np.abs((1.5 * M - 0.2 * L).toarray()) * d[:, None] * c
    lo, hi = min(A.max(0).min(), A.max(1).min()), A.max()
    band = max(hi, 1 / lo)
    assert maxima_within(M.tocsr(), L.tocsr(), 1.5, -0.2, d, c, band * 1.0001)
    assert not maxima_within(M.tocsr(), L.tocsr(), 1.5, -0.2, d, c, band * 0.9999)
    empty = sp.diags(np.r_[0.0, np.ones(39)]).tocsr().astype(dtype)
    assert not maxima_within(empty, empty, 1.0, 1.0, np.ones(40), np.ones(40), 1e100)


@pytest.mark.parametrize("shape", [(40, 40), (30, 45)])
def test_compiled_equilibration_is_the_one_of_dense_matrices(rng, shape):
    from conatus.discretize.equation_scale import equilibration_factors
    A = sp.random(*shape, 0.15, random_state=rng, format="csr")
    A.data = A.data * 10.0**rng.uniform(-12, 12, A.nnz) * np.exp(1j * rng.uniform(0, 6, A.nnz))
    for sparse, dense in zip(equilibration_factors(A, max_scaling), equilibration_factors(A.toarray()), strict=True):
        assert np.array_equal(sparse, dense) and np.ptp(np.log2(dense)) > 10


# ------------------------------------------------------------------------------------------ in a time stepper
def flow(geometry, scheme="RK222", dt=1e-3):
    annulus = geometry == "annulus"
    m = cn.Model(cn.Annulus(1, 2) if annulus else cn.Box(x=cn.periodic(2), z=cn.walls(0, 1)), nu=0.02)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.equations("dt(u) - nu*lap(u) + grad(p) = -u@grad(u)" + ("" if annulus else " + T*ez"), "div(u) = 0",
                "dt(T) - nu*lap(T) = -u@grad(T)")
    m.at("walls", u=0, T=0)
    s = m.simulate((8, 16), scheme=scheme, dt=dt)
    s.initial(T=(lambda phi, r: (r - 1) * (2 - r) * np.cos(phi)) if annulus else
              (lambda x, z: np.sin(np.pi * z) * (1 + np.cos(np.pi * x))))
    return s.solver


@pytest.mark.parametrize("geometry", ["box", "annulus"])
def test_factors_are_computed_once_per_octave(monkeypatch, geometry):
    from conatus.timestep import polar, system
    sv, made = flow(geometry), []
    for module in (system, polar):
        monkeypatch.setattr(module, "unit_scalings", lambda mats, dtype: made.append(1) or unit_scalings(mats, dtype))
    for k in range(12):
        sv.set_dt(1e-3 * 1.02**k)
        sv.step()
    batches = len(sv.system._factors[next(iter(sv.system._factors))])
    assert 1 <= len(made) <= 2 * batches                       # an operator per step, at most two octaves


@pytest.mark.parametrize("geometry", ["box", "annulus"])
def test_a_restart_within_an_octave_keeps_the_bits(geometry, tmp_path):
    one, steps = flow(geometry), [1e-3 * 1.05**k for k in range(16)]
    for k, dt in enumerate(steps):
        if k == 9:
            path = one.save_checkpoint(tmp_path / "ck")
        one.set_dt(dt)
        one.step()
    two = flow(geometry, dt=steps[8])
    two.load_checkpoint(path)
    for dt in steps[9:]:
        two.set_dt(dt)
        two.step()
    assert np.array_equal(one.X, two.X) and np.any(one.X)


def test_operators_kept_on_one_pattern_give_the_bits_of_the_sparse_sum():
    y = flow("box").system
    a, b = 1.3, -0.7e-3
    for k, bucket in enumerate((*y._buckets, *y._cbuckets)):
        for _again in range(2):
            mats = list(y._assembled(a, b))[k][0]
            for i, A in zip(bucket[0], mats, strict=True):
                s = y.slots[i] if k < len(y._buckets) else y.slots[i].cz
                B = (a * s.M + b * s.L).tocsr()[s.rperm][:, s.cperm]
                assert np.array_equal(A.toarray(), B.toarray()) and A.has_sorted_indices
