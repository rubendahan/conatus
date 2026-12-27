"""The eigenvalue unit of a pencil whose rows are grouped by equation and component.

The unit is the slowest rate of the pencil. A row far below the median rate of its own group is a
truncation row and is left out; the median is that of the group, not its fastest row and not the
median of all the equations, and the parts of a decoupled pencil keep their groups.

Oracles: diagonal pencils, whose rates are their entries; wave pairs, whose rates are the singular
values of their coupling.
"""
from types import SimpleNamespace

import numpy as np
import pytest

try:                                                    # the dense pencil code, wherever it lives
    from conatus._kernels.pencil import eigen_scale, pencil_groups, solve_dense
except ImportError:
    from conatus.solvers.evp import eigen_scale, pencil_groups, solve_dense


def test_the_median_of_the_group_sets_its_floor_not_the_fastest_row():
    """Rates 1, 1e3, 1e3, 1e10 in one equation: 1 is slow, not a truncation row."""
    L = -np.diag([1.0, 1e3, 1e3, 1e10])
    assert eigen_scale(L, np.eye(4), row_groups=np.zeros(4, int)) == 1.0


def test_a_slow_equation_beside_a_fast_one_keeps_its_rate():
    """Rates 1e-4 (three rows of one equation) and 1e6 (four rows of another): the unit is 1e-4."""
    L = -np.diag([1e-4] * 3 + [1e6] * 4)
    assert eigen_scale(L, np.eye(7), row_groups=np.array([0] * 3 + [1] * 4)) == 1e-4


def test_two_rows_above_rounding_do_not_make_a_median():
    """Rates 1 and 1e10 with a third row whose mass is rounding: the group has two rows with mass,
    too few for a median, and the slow rate stays the unit."""
    L, M = -np.diag([1.0, 1e10, 1.0]), np.diag([1.0, 1.0, 1e-17])
    assert eigen_scale(L, M, row_groups=np.zeros(3, int)) == 1.0


def test_groups_separate_equations_components_and_unknowns():
    gm = SimpleNamespace(rows=[(0, (0,), "eq"), (0, (0,), "eq"), (0, (1,), "eq"), (1, (), "eq"), (1, (), "bc")],
                         cols=[("u", (0,), "var"), ("u", (1,), "var"), ("p", (), "var"), ("p", (), "var")])
    rg, cg = pencil_groups(gm)
    assert rg[0] == rg[1] and np.unique(rg).size == 4
    assert cg[2] == cg[3] and np.unique(cg).size == 3


@pytest.mark.parametrize("Z", [1e9, 1e12])
def test_decoupled_parts_keep_their_groups(Z):
    """Two uncoupled wave pairs s u = Z c D v, s v = (c / Z) D^T u with c = 1 and 1e12: the impedance
    Z only sets the unit of v, so s = +-c sigma(D). Each part needs the groups of its unknowns to
    put them in comparable units."""
    n = 4
    D = np.random.default_rng(3).standard_normal((n, n)) + 3 * np.eye(n)
    L = np.zeros((4 * n, 4 * n))
    for k, c in enumerate((1.0, 1e12)):
        u, v = slice(2 * k * n, (2 * k + 1) * n), slice((2 * k + 1) * n, (2 * k + 2) * n)
        L[u, v], L[v, u] = -Z * c * D, -c / Z * D.T
    g = np.repeat(np.arange(4), n)
    res = solve_dense(L, np.eye(4 * n), groups=(g, g))
    sig = np.linalg.svd(D, compute_uv=False)
    for s in np.r_[sig, -sig, 1e12 * sig, -1e12 * sig]:
        assert np.min(np.abs(res.values - s)) < 1e-9 * abs(s), (s, res.values)


def test_system_row_groups_separate_two_equations():
    import conatus as cn
    from conatus.expert import ir_system
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), r=0.1)
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) - r*u - dx(dx(u)) = -u*u*u", "dt(v) + v - 1e6*dx(dx(v)) = -v*v*v")
    s = ir_system(m.compile(8, dealias=2).problem, ["r"])
    g = np.asarray(s.row_groups)
    assert g.shape == (s.n,) and np.unique(g).size == 2
    # the rows of the slow equation are those whose rate stays below 1e3 (k <= 4)
    J = np.asarray(s.J(np.zeros(s.n), None))
    slow = np.abs(J).max(axis=1) < 1e3
    assert np.unique(g[slow & (np.abs(J).max(axis=1) > 1.5)]).size == 1
