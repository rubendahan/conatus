"""0.5.3 (7B-7, D7): a curved time stepper takes an equation written times any constant.

The condition estimate of the factorizations was read on the matrix as written: from c = 1e6 a heat
equation c (dt(u) - lap(u)) = 0 was refused as "numerically singular". Oracles: the same run with
c = 1; the decay rate of the first disk mode, j_{0,1}^2 (scipy)."""
import numpy as np
import pytest
from scipy.special import j0, jn_zeros

import conatus as cn
from conatus.errors import RankError
from conatus.timestep import polar

GEOMETRIES = {
    "disk": (lambda: cn.Disk(1.0), "wall", lambda phi, r: (1 - r * r) * (1 + 0.2 * r * np.cos(phi)), (16, 16)),
    "annulus": (lambda: cn.Annulus(1.0, 2.0), "walls", lambda phi, r: (r - 1) * (2 - r), (16, 16)),
    "ball": (lambda: cn.Ball(1.0), "wall", lambda phi, theta, r: 1 - r * r, (8, 4, 12)),
    "shell": (lambda: cn.Shell(1.0, 2.0), "walls", lambda phi, theta, r: (r - 1) * (2 - r), (8, 4, 12))}


def heat(name, c, *, init=None, scheme="SBDF2", dt=1e-3, steps=20):
    geo, wall, u0, N = GEOMETRIES[name]
    m = cn.Model(geo())
    m.scalar("u")
    m.equations(f"{c!r}*(dt(u) - lap(u)) = 0")
    m.at(wall, u=0)
    sim = m.simulate(N, scheme=scheme, dt=dt)
    sim.initial(u=init or u0)
    sim.run(steps=steps)
    return np.array(sim.grid("u"))


@pytest.mark.parametrize("name", list(GEOMETRIES))
def test_equation_times_a_constant(name):
    ref = heat(name, 1.0)
    for c in (1e-12, 1e-6, 1e6, 1e8, 1e12):
        assert np.max(np.abs(heat(name, c) - ref)) <= 1e-12 * np.max(np.abs(ref)), c


def test_decay_rate_of_the_disk():
    k = float(jn_zeros(0, 1)[0])
    def mode(phi, r):
        return j0(k * r) + 0 * phi
    u0 = heat("disk", 1e9, init=mode, scheme="RK443", dt=1e-3, steps=1)
    u1 = heat("disk", 1e9, init=mode, scheme="RK443", dt=1e-3, steps=41)
    rate = -np.log(np.abs(u1).max() / np.abs(u0).max()) / 0.04
    assert abs(rate / k**2 - 1) < 1e-7


def test_a_singular_group_is_still_refused():
    """The estimate itself, on a factorized bucket: singular in any scaling, regular in any scaling."""
    import scipy.sparse as sp

    class Dense:
        dtype = np.dtype(complex)

        def __init__(self, mats):
            self.mats = mats

        def solve(self, b):
            return np.stack([np.linalg.solve(A.toarray(), x) for A, x in zip(self.mats, b, strict=True)])

        def judge(self, measured=None):                              # the accuracy of its solves: not tested here
            pass

    rng = np.random.default_rng(1)
    A = rng.standard_normal((12, 12)) + 12 * np.eye(12)
    B = A.copy()
    B[:, 3] = B[:, 5] * (1 + 1e-15) + 1e-15 * rng.standard_normal(12)        # two equal columns
    for k in (1e-12, 1.0, 1e12):
        D = np.diag(np.where(np.arange(12) < 6, k, 1.0))
        polar._conditioned_batch([sp.csr_matrix(D @ A)], ["g"], (1, 1), Dense, [np.full(12, "u")])
        M = [sp.csr_matrix(D @ B)]
        with pytest.raises(RankError, match="numerically singular"):
            polar._conditioned_batch(M, ["g"], (1, 1), Dense, [np.full(12, "u")])


def test_the_refined_solve_of_an_equilibrated_bucket_is_judged(monkeypatch):
    """The known-solution solves go through the refined solve in use: an error put there is refused, named, and
    not counted in a column without a name (a tau)."""
    import scipy.sparse as sp

    from conatus.errors import NumericalError
    from conatus.runtime.banded import BorderedBandedBatch
    n = 14
    A = 1e14 * (np.triu(np.tril(np.random.default_rng(2).standard_normal((n, n)), 2), -2) + 6 * np.eye(n))
    A[0] = 1.0
    names = np.array(["u"] * (n - 1) + [""])

    def bucket():
        return polar._conditioned_batch([sp.csr_matrix(A)], ["m=3"], (1, 1), lambda M: BorderedBandedBatch(
            M, [0], dtype=complex, labels=["m=3"], judge=False), [names])
    bucket()
    right = polar._EquilibratedBatch.solve

    def spoilt(j):
        def solve(self, b, transpose=False):
            x = right(self, b, transpose)
            x[0, j] *= 1 + 1e-5
            return x
        return solve
    monkeypatch.setattr(polar._EquilibratedBatch, "solve", spoilt(4))
    with pytest.raises(NumericalError, match=r"group \[m=3\].*not solved to rounding"):
        bucket()
    monkeypatch.setattr(polar._EquilibratedBatch, "solve", spoilt(n - 1))
    bucket()


def test_an_equilibrated_bucket_solves_the_system_and_its_transpose():
    import scipy.sparse as sp

    from conatus.runtime.banded import BorderedBandedBatch
    rng = np.random.default_rng(2)
    n = 14
    A = np.triu(np.tril(rng.standard_normal((n, n)), 2), -2) + 6 * np.eye(n)
    A[0] = 1.0
    A[1:] *= 1e14                                                    # the equation, not the condition
    b = rng.standard_normal((1, n)) + 0j

    def make(M):
        return BorderedBandedBatch(M, [0], dtype=complex)
    batch = polar._conditioned_batch([sp.csr_matrix(A)], ["g"], (1, 1), make, [np.full(n, "u")])
    assert isinstance(batch, polar._EquilibratedBatch)
    for M, t in ((A, False), (A.T, True)):
        ref = np.linalg.solve(M, b[0])
        assert np.max(np.abs(batch.solve(b, transpose=t)[0] - ref) / np.abs(ref).max()) < 1e-11
    error, backward = batch.check_solves([np.full(n, "u")])[0]
    assert error < 1e-12 and backward < 1e-14 and batch.batch.verdicts[0].error == error
    plain = polar._conditioned_batch([sp.csr_matrix(A / 1e14 + np.diag([1.0] + [0.0] * (n - 1)))], ["g"], (1, 1), make, [np.full(n, "u")])
    assert isinstance(plain, BorderedBandedBatch)                    # untouched below the bound


@pytest.mark.parametrize("name", ["disk", "annulus", "ball"])
def test_stokes_with_scaled_equations(name):
    """Momentum and continuity times 1e-12 to 1e12, apart and together: the same flow. On an
    annulus and a shell the continuity equation times 1e-12 is still refused (RankError)."""
    geo, wall, _, N = GEOMETRIES[name]

    def run(cm, cc):
        m = cn.Model(geo())
        m.velocity("u")
        m.pressure("p")
        if name == "ball":
            m.given(F=lambda phi, theta, r: np.stack([r * np.sin(theta) + 0 * phi, 0 * r * theta * phi,
                                                      r * r * np.cos(theta) + 0 * phi]), rank=1)
        else:
            m.given(F=lambda phi, r: np.stack([r * (1 - r) + 0 * phi, r * np.cos(phi)]), rank=1)
        m.equations(f"{cm!r}*(dt(u) - lap(u) + grad(p)) = {cm!r}*F", f"{cc!r}*div(u) = 0")
        m.at(wall, u=0)
        sim = m.simulate(N, scheme="SBDF2", dt=1e-3)
        sim.run(steps=5)
        return np.array(sim.grid("u"))
    ref = run(1.0, 1.0)
    small = () if name == "annulus" else ((1.0, 1e-12), (1e12, 1e-12))
    for cm, cc in ((1e-12, 1.0), (1e12, 1.0), (1.0, 1e12), (1.0, 1e-8), *small):
        assert np.max(np.abs(run(cm, cc) - ref)) <= 1e-11 * np.max(np.abs(ref)), (cm, cc)
