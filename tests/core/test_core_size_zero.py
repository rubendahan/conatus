"""A system of size n = 0 is refused when the solver is built (N4).

On 0.5.0 ``BorderedBanded*(n=0)`` and ``Imex*(n=0)`` were built, then their first solve reached
LAPACK ``gbtrs`` with an illegal ``ldb``: a RuntimeError, and the LAPACK error handler wrote a line
to the process's stdout. The contract: ``ValueError`` at construction, nothing written to stdout.
Controls: n = 1 builds and solves exactly (x = b / a)."""
import numpy as np
import pytest

from conatus.runtime import _core as core

Z = np.zeros(1, dtype=np.int32)          # indptr of an empty 0 x 0 matrix
E = np.zeros(0, dtype=np.int32)          # no column index
D0 = np.zeros(0)                         # no value


@pytest.mark.parametrize("cls", ["BorderedBandedD", "BorderedBandedZ"])
def test_a_banded_solver_of_size_zero_is_refused_when_built(cls, capfd):
    data = D0.astype(complex) if cls.endswith("Z") else D0
    with pytest.raises(ValueError, match="n must be >= 1"):
        getattr(core, cls)(0, Z, E, data, [])
    out, _ = capfd.readouterr()
    assert out == ""                     # no LAPACK error line on stdout


@pytest.mark.parametrize("cls", ["ImexD", "ImexZ"])
def test_an_integrator_of_size_zero_is_refused_when_built(cls, capfd):
    if not hasattr(core, cls):
        pytest.skip(f"{cls} is not built in this core")
    data = D0.astype(complex) if cls.endswith("Z") else D0
    with pytest.raises(ValueError, match="n must be >= 1"):
        getattr(core, cls)(0, Z, E, data, Z, E, data, [], "RK222", 0.1)
    out, _ = capfd.readouterr()
    assert out == ""


def test_size_one_still_builds_and_solves_exactly():
    ip, ix = np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int32)
    s = core.BorderedBandedD(1, ip, ix, np.array([4.0]), [])
    x = np.asarray(s.solve(np.array([[2.0]]))).ravel()
    assert x[0] == 0.5                   # 2 / 4, exact in binary
