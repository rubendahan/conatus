"""F956 (0.5.1): growth curves do not depend on units, time unit, equation scale or order.
Plane Couette Re = 400, (kx, kz) = (0.5, 1.5): the same physics with v in units 1e-6 and w in 1e6
(table and energy weights rescaled), time in units 1e-3, the wall-normal coordinate stretched by
1e3, the unknowns reordered, and (tau generator) every equation of the descriptor multiplied by
10^(-8..8). Oracle: G(t) of the unscaled problem (a change of units cannot change it).
"""
from _acceptance import check, passed, start
start(956, "growth curves invariant under units and ordering")
import dataclasses  # noqa: E402
import warnings  # noqa: E402
import numpy as np  # noqa: E402
import sympy  # noqa: E402
from conatus.errors import CorrectnessWarning  # noqa: E402
from conatus.nonmodal import ModalSystem, Y, exp_norm, parallel_shear_flow, state_space  # noqa: E402


def rescaled(m, lam, c=1.0, H=1.0):
    def op(o, f):
        return {k: sympy.sympify(v).subs(Y, Y / H) * f * H ** k for k, v in o.items()}
    A = {(i, j): op(o, sympy.Float(lam[j] / lam[i] / c)) for (i, j), o in m.A.items()}
    G = {(i, p): op(o, sympy.Float(1 / lam[i] / c)) for (i, p), o in m.G.items()}
    C = {(p, j): op(o, sympy.Float(lam[j])) for (p, j), o in m.C.items()}
    w = {i: m.weights[i] * lam[i] ** 2 for i in m.state}
    return ModalSystem(m.name, tuple(H * b for b in m.bounds), m.state, w, m.multipliers, A, G, C, m.bcs)


base = parallel_shear_flow(Y, kx=0.5, kz=1.5, Re=400.0, walls="no-slip")
N, ts = 24, np.array([1e-3, 0.5, 5.0, 20.0])
one = {"u": 1.0, "v": 1.0, "w": 1.0}


def curve(desc, gen, c=1.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CorrectnessWarning)
        ss = state_space(desc, generator=gen, infinite_tol=1e-10)
    return np.array([exp_norm(ss, t * c) ** 2 for t in ts])


for gen in ("galerkin", "tau"):
    ref = curve(base.discretize(N), gen)
    cases = {"units v 1e-6, w 1e6": (rescaled(base, {"u": 1.0, "v": 1e-6, "w": 1e6}), 1.0),
             "time unit 1e-3": (rescaled(base, one, c=1e3), 1e3),
             "coordinate x 1e3": (rescaled(base, one, H=1e3), 1.0),
             "order (w, u, v)": (ModalSystem(base.name, base.bounds, ("w", "u", "v"), base.weights,
                                             base.multipliers, base.A, base.G, base.C, base.bcs), 1.0)}
    for name, (m, c) in cases.items():
        g = curve(m.discretize(N), gen, c)
        check(np.allclose(g, ref, rtol=1e-8, atol=0), f"{gen}, {name}: {g / ref - 1}")
    if gen == "tau":
        d = base.discretize(N)
        D = 10.0 ** np.random.default_rng(1).uniform(-8, 8, d.M.shape[0])
        g = curve(dataclasses.replace(d, M=D[:, None] * d.M, L=D[:, None] * d.L), gen)
        check(np.allclose(g, ref, rtol=1e-8, atol=0), f"tau, equations scaled: {g / ref - 1}")
passed("G(t) unchanged to 1e-8 under units, time unit, stretching, order and equation scaling")
