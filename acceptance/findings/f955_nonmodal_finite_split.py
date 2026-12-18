"""F955 (GPT numerical review GL14, cleanliness audit 11/11 finding 1): finite modes removed as infinite.
nonmodal.reduce_pencil split the QZ pairs with |beta| > infinite_tol |alpha| on the pencil divided by
its largest entry (an absolute bound on |s|) and its gap test accepted a split between two finite
clusters: u_t = -s u, v_t = 1e5 s v (M = I, eight finite modes) lost four at s = 1e6 and gave the
gain 0.99998 for e^2; (L, M) = (diag(-1, 1), diag(1e-12, 1)) lost its root 1e12 with
infinite_tol = 1e-10, the value of its own error message. Oracle: exact eigenvalues and gains of
diagonal systems. Sweep s = 1e-12 .. 1e12, both variable orders, an extra variable, both generators.
Control: a rounding-noise mass entry (M = diag(1, 1e-18)) is still infinite.
"""
from _acceptance import check, passed, refused, start
start(955, "nonmodal reduction never labels a finite mode infinite")
import warnings  # noqa: E402
import numpy as np  # noqa: E402
import sympy  # noqa: E402
from conatus.errors import CorrectnessWarning  # noqa: E402
from conatus.nonmodal import ModalSystem, energy_growth, state_space  # noqa: E402
from conatus.nonmodal.pencil import reduce_pencil  # noqa: E402


def system(s, order, extra):
    st = order + (("w",) if extra else ())
    A = {("u", "u"): {0: sympy.Float(-s)}, ("v", "v"): {0: sympy.Float(1e5 * s)}}
    if extra:
        A[("w", "w")] = {0: sympy.Float(-3 * s)}
    return ModalSystem("two rates", (-1.0, 1.0), st, {n: 1.0 for n in st}, (), A, {}, {}, ())


n = 0
for s in 10.0 ** np.arange(-12, 13, 1):
    for order in (("u", "v"), ("v", "u")):
        for extra in (False, True):
            d = system(s, order, extra).discretize(4)
            for gen in ("galerkin", "tau"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", CorrectnessWarning)
                    ss = state_space(d, generator=gen, infinite_tol=1e-10)
                g = energy_growth(ss, 1 / (1e5 * s))
                check(ss.k == d.M.shape[0] and abs(g / np.exp(2) - 1) < 1e-10,
                      f"s={s:g} {order} extra={extra} {gen}: k = {ss.k} of {d.M.shape[0]}, gain {g!r}")
                n += 1


def red(J, M):
    return reduce_pencil(np.asarray(M, complex), -np.asarray(J, complex), np.arange(2), np.eye(2),
                         infinite_tol=1e-10)


with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    A, _, ninf, _, _ = red(np.diag([1.0, -1.0]), np.diag([1e-12, 1.0]))
lam = np.sort(np.linalg.eigvals(A).real)
check(ninf == 0 and np.allclose(lam, [-1, 1e12], rtol=1e-10, atol=0), f"(1e12, -1): {lam}, n_inf {ninf}")
check(any(issubclass(x.category, CorrectnessWarning) for x in w), "the disagreeing infinite_tol is warned")
A, _, ninf, _, _ = red(np.diag([-1.0, 1.0]), np.diag([1.0, 1e-18]))
check(ninf == 1 and A.shape == (1, 1) and abs(A[0, 0] + 1) < 1e-14, "control: noise row infinite")
ok, exc = refused(red, np.eye(2), np.zeros((2, 2)))
check(ok and "no finite eigenvalue" in str(exc), f"empty reduction: {exc!r}")
passed(f"{n} sweep cases with every mode kept and gain e^2; 1e12 kept; noise row infinite; empty typed")
