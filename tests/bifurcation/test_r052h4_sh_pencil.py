"""Lot r052h4 (0.5.2): the Swift-Hohenberg pencil of tutorial 10 keeps its finite eigenvalues.

At the bifurcation r = 0 the rate of the critical mode k = 1 is the rounding residue (about 1e-16)
of (1 - k^2)^2. pencil_spectrum took it as the eigenvalue unit (the slowest row of a bare pencil),
M = I was then numerically singular in that unit, and the seven exact roots -(1 - k^2)^2,
k = 0, 2, ..., 7, were removed from the result with a CorrectnessWarning ("left out"). The rows of
a model's system are known (``system.row_groups``): within one equation a rate below UNIT_FLOOR
times the median does not set the unit, as in solve_dense for a model's pencil.
Oracle: the exact eigenvalues -(1 - k^2)^2 of the linear operator (the cosine modes of the even
subspace at N = 16).
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.bifurcation.equilibria import generalized_eigenvalues, pencil_spectrum
from conatus.errors import CorrectnessWarning
from conatus.expert import EVEN, IVP, Reflection, SymmetrySubspace, ir_system

EXACT = np.array([-(1.0 - k * k) ** 2 for k in range(8)])     # k = 1 is the critical mode (0)


def _swift_hohenberg(N=16):
    """The system of tutorial 10 (one wavelength 2 pi, even subspace) at r = 0."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="Swift-Hohenberg", r=0.0)
    m.scalar("u")
    m.define("S(f) = f + dx(dx(f))")
    m.equations("dt(u) - r*u + S(S(u)) = -u*u*u")
    c = m.compile(N, dealias=2)
    even = IVP(c.problem.variables, name=c.problem.name,
               symmetry=SymmetrySubspace(Reflection(c.coordsys["x"], about=0), u=EVEN))
    for eq in c.problem.equations:
        even.add_equation(eq)
    return ir_system(even, ["r"])


@pytest.fixture(scope="module")
def sh():
    s = _swift_hohenberg()
    x0 = np.zeros(s.n)
    J = np.asarray(s.J(x0, None))
    M = np.asarray(s.M.toarray() if hasattr(s.M, "toarray") else s.M, float)
    return s, J, M


def _check(values):
    v = np.sort(np.asarray(values).real)
    assert v.size == EXACT.size, v
    ex = np.sort(EXACT)
    big = ex != 0
    assert np.all(np.abs(v[big] - ex[big]) <= 1e-12 * np.abs(ex[big])), v - ex
    assert np.all(np.abs(v[~big]) <= 1e-12 * np.abs(ex).max()), v[~big]


def test_row_groups_of_the_model_system(sh):
    s, J, _M = sh
    assert s.row_groups is not None and s.row_groups.shape == (s.n,)
    assert np.unique(s.row_groups).size == 1          # one scalar equation
    # the critical rate is at rounding level, not an exact zero (the case of the lot)
    assert 0 < np.min(np.abs(np.diag(J))) < 1e-12


@pytest.mark.parametrize("c", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("d", [1e-6, 1.0, 1e6])
def test_all_finite_roots_kept_without_warning(sh, c, d):
    s, J, M = sh
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        w = generalized_eigenvalues(c * J, d * M, row_groups=s.row_groups)
    _check(np.asarray(w) * d / c)
    spec = pencil_spectrum(c * J, d * M, row_groups=s.row_groups)
    assert spec.ambiguous == 0 and spec.ambiguous_values.size == 0
    assert spec.count_range(0.0) == (0, 0)


def test_normal_form_and_amplitude_equation_do_not_warn(sh):
    from conatus.expert import amplitude_equation, cos_mode_observable
    s, _J, _M = sh
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        landau = amplitude_equation(s, np.zeros(s.n), "r", kind="stationary",
                                    observable=cos_mode_observable(s, "u"))
    assert not [w for w in W if "left out" in str(w.message)], [str(w.message) for w in W]
    assert abs(landau.g3 + 0.75) < 1e-12


def test_bare_pencil_keeps_the_reviewed_rule(sh):
    # without the rows' equations the pencil is, up to the scale of each equation, J = -I,
    # M = diag(1, 1e-16, ...): the seven roots stay ambiguous, reported, never silent
    _s, J, M = sh
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        w = generalized_eigenvalues(J, M)
    assert any("left out" in str(x.message) for x in W)
    spec = pencil_spectrum(J, M)
    assert w.size + spec.ambiguous_values.size == EXACT.size
    _check(np.concatenate([w, spec.ambiguous_values]))


@pytest.mark.parametrize("J, M, noise", [
    (-np.eye(2), np.diag([1.0, 1e-17]), -1e17),                            # F733's pencil
    (-np.diag([1.0, 1e13, 1.0]), np.diag([1.0, 1.0, 2e-17]), -5e16),
])
def test_noise_row_in_a_group_stays_removed_and_reported(J, M, noise):
    # review r052h4_adv, A: given as one group, the noise row of M set the group's median, the
    # genuine rate fell under UNIT_FLOOR and the noise root came back finite, without a warning.
    # The median is now over rows whose M is above rounding, and only with UNIT_FLOOR_MIN_ROWS of
    # them; fewer: the bare rule
    groups = np.zeros(J.shape[0], int)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        w = generalized_eigenvalues(J, M, row_groups=groups)
    assert any("left out" in str(x.message) for x in W)
    assert np.all(np.abs(w) < 1e14), w
    spec = pencil_spectrum(J, M, row_groups=groups)
    # removed and reported with its value (the bare rule also flags 1e13 of the second pencil as
    # an ambiguous root kept among the values)
    assert spec.ambiguous_values.size == 1
    assert abs(spec.ambiguous_values[0] / noise - 1) < 1e-8, spec.ambiguous_values
