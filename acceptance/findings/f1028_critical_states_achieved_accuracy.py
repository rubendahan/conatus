"""F1028 (r052h, review r051s2_adv, D-ii): critical() at a triple root returned r_c = 1.0000072 for
xtol = 1e-9 (error 7.2e-6, the eps^(1/3) conditioning of g = (r - 1)^3 written expanded) with
nothing in the log or the warnings (0.5.0, 0.5.1). Fix: the achieved accuracy (rounding of the
growth, measured by its scatter at p +- h, over the exact slope) is stated, with a
CorrectnessWarning, in CriticalPoint.accuracy / accuracy_note, explain() and repr.
Oracle: the roots of the polynomial growth rates (1 and 1.1). Control: a simple root keeps xtol
and says nothing.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1028, "critical(): achieved accuracy stated at a multiple root")
from conatus.errors import CorrectnessWarning  # noqa: E402
from conatus.expert import (EVP, CartesianCoordinates, ComplexFourier, Domain, Field,  # noqa: E402
                            Parameter, ParametricEVP, critical, diff)


def pencil(g):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [ComplexFourier(x, 4, (0, 2 * np.pi), dealias=1)])
    u, r, s = Field("u", D), Parameter("r", 1.0), Parameter("s", dtype=complex)
    pb = EVP([u], eigenvalue=s, name="toy")
    pb.add_equation((s * u - g(r) * u - diff(diff(u, x), x), 0))
    return ParametricEVP(pb, [r])


def run(g, br):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        cp = critical(pencil(g), "r", bracket=br, xtol=1e-9)
    said = [w for w in W if issubclass(w.category, CorrectnessWarning)
            and "achieved accuracy" in str(w.message)]
    return cp, said


cp, said = run(lambda r: r ** 3 - 3 * r * r + 3 * r - 1, (0.3, 1.9))
err = abs(cp.value - 1.0)
acc = getattr(cp, "accuracy", float("nan"))
check(bool(said) and acc >= err, f"triple root: r_c = {cp.value:.12g} (error {err:.1e}), stated "
      f"accuracy {acc}, warnings {len(said)}")
cp, said = run(lambda r: 0.01 - (r * r - 2 * r + 1), (0.95, 3.0))
check(abs(cp.value - 1.1) < 1e-12 and not said, f"simple root: r_c = {cp.value:.12g}, warnings {len(said)}")
passed()
