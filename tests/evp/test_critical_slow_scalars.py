"""critical() with slow scalars beside a fast one. Six models in which 0.5.2 returned a wrong threshold with
verified=True, an accuracy of 1e-8 and no warning. Reference by hand: the leading slow scalar obeys
s a C = r a (C'' + g C) with C = 0 at both walls, and the others have a smaller g, so the threshold is pi^2."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.solvers import critical

# modes, slow rate, step of g between two slow scalars, fast rate, factor of each slow equation; error of 0.5.2
CASES = [
    pytest.param(32, 0.01986654067785727, 1.0, 42.68579310191391, [85870164058660.31, 1.0, 1.0], id="1.7e-3"),
    pytest.param(32, 0.012619987893850942, 1.0, 60983.080509697305,
                 [2.031876666512221e+16, 1.0, 35679.273663917054, 2234759817.271592], id="6.9e-4"),
    pytest.param(32, 0.008379822430244628, 0.1, 9297.453109027247,
                 [1153344230142103.2, 1.6397585539521304e+16, 280642943.5455911, 252439231.5517333], id="3.0e-4"),
    pytest.param(24, 0.0025952845791215357, 0.001, 52.07616343444139,
                 [30606169572229.93, 15739737679.029743, 1.0, 6826233500168.831, 403.7745889722186,
                  73823336.78334771], id="2.9e-5"),
    pytest.param(32, 0.0008858522323282061, 1.0, 6578.358148109487,
                 [7555482069221759.0, 1.0, 22328876994988.332, 5.306657832555826e+18, 5805442220686.03], id="3.4e-6"),
    pytest.param(24, 0.0007710840591806495, 0.001, 19369.722184770897,
                 [6828957852378454.0, 164516476668441.16, 146809805.35249037, 2056220464496943.8, 1.0], id="2.6e-6"),
]


@pytest.mark.parametrize("N,rate,gap,fast,factor", CASES)
def test_threshold_of_slow_scalars_beside_a_fast_one(N, rate, gap, fast, factor):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), g=1.0)
    names = ["T"] + [f"C{j}" for j in range(len(factor))]
    for q in names:
        m.scalar(q)
    m.eigenvalue("s", growth="real")
    m.equations(f"s*T = {fast!r}*dz(dz(T))",
                *[f"s*({a!r}*{q}) = ({rate * a!r})*(dz(dz({q})) + (g - {gap * j!r})*{q})"
                  for j, (q, a) in enumerate(zip(names[1:], factor, strict=True))])
    m.at("walls", *[f"{q} = 0" for q in names])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = critical(m.parametric(N, over="g"), "g", bracket=(8.0, 11.3), xtol=1e-9)
    assert found.verified
    assert abs(found.value - np.pi ** 2) <= 1e-7 * np.pi ** 2, found.value
