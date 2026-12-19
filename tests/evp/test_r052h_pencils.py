"""Lot (0.5.2): solve_dense refines the pairs QZ resolves only in the slowest unit (review
r051s2_adv, C3). Oracle: the eigenvalues of the diagonal factors (V mixes the columns only), and
scipy on the pencil written in the fast unit."""
import numpy as np
import pytest

from conatus.expert import solve_dense


def _pencil(eq=1.0):
    rng = np.random.default_rng(3)
    V = np.eye(3) + 0.2 * rng.standard_normal((3, 3))
    L = -np.diag([1.0, 2.0, 1e5]) @ V
    M = np.diag([1.0, 1.0, 1e-8]) @ V
    L[2] *= eq
    M[2] *= eq
    return L, M


@pytest.mark.parametrize("t", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("eq", [1.0, 1e-12, 1e12])
def test_genuine_small_mass_row_keeps_its_digits_in_every_unit(t, eq):
    """C3: 9.9997e12 for 1e13 (3e-5) at t = 1 and 1e12, exact at t = 1e-12."""
    L, M = _pencil(eq)
    r = solve_dense(t * L, M)
    w = np.sort(r.values.real / t)
    assert w.size == 3, r.log
    assert np.max(np.abs(w - [1.0, 2.0, 1e13]) / [1.0, 2.0, 1e13]) < 1e-12, (w, r.log)
    assert np.max(r.residuals) < 1e-12


def test_resolved_pencil_is_not_touched():
    """Control: QZ resolves L = -diag(1, 2, 3) V, M = V; no pair is refined, values as QZ gives."""
    rng = np.random.default_rng(3)
    V = np.eye(3) + 0.2 * rng.standard_normal((3, 3))
    r = solve_dense(-np.diag([1.0, 2.0, 3.0]) @ V, V)
    assert not any("refined" in s for s in r.log)
    assert np.allclose(np.sort(r.values.real), [1.0, 2.0, 3.0], rtol=1e-13, atol=0)


# ------------------------------------------------------------------ C2 (review r051s2_adv)
@pytest.mark.parametrize("t", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("row,f", [(None, 1.0), (1, 1e-12), (1, 1e12), (0, 1e-20), (2, 5e16)])
def test_pencil_spectrum_split_does_not_depend_on_equation_scale_or_time_unit(t, row, f):
    """The noise pencil of test_f7 (J = diag(1, 1e13, 1), third row of M = 1e-17 (1, -2, 1)): its
    third root is infinite in exact arithmetic and is removed, reported ambiguous. With the split on
    J and M at unit size (0.5.0, 0.5.1) it was kept as 1e17 or removed as an unrelated equation was
    multiplied by 1e12 or 1e-12. Since pencil_spectrum splits as solve_dense does: the
    same count in every unit and equation scaling, and the same as solve_dense."""
    from conatus.bifurcation.equilibria import pencil_spectrum
    J = t * np.diag([1.0, 1e13, 1.0])
    M = np.diag([1.0, 1.0, 0.0])
    M[2] = 1e-17 * np.array([1.0, -2.0, 1.0])
    if row is not None:
        J[row] *= f
        M[row] *= f
    s = pencil_spectrum(J, M)
    r = solve_dense(-J, M)
    assert s.values.size == 2 and s.ambiguous_removed.size == 1, s.note
    assert s.values.size == r.values.size
    assert np.allclose(np.sort(s.values.real), np.sort(t * np.array([1.0, 1e13])), rtol=1e-12)
