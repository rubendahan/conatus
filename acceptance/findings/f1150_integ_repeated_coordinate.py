"""F1150: a repeated coordinate of integ() silently became a single integral.

integ(b, x, x), integ(b, (x, x)) and integ(b, (x, z), x) were read as integ(b, x) and
integ(b, x, z): on b = 1 over a 2 pi period the text shows the double integral 4 pi^2 and the
value was 2 pi, without a word (0.5.0 to 0.5.2). The Python API did the same: integ(b, (x, x))
returned integ(b, x). Fix: the repeat is refused with a typed error naming the coordinate, in the
text and in the API, with the same message. Oracle: the iterated integral of the text in closed
form (each integral along x of a function constant in x multiplies by the period); control:
integ(b, x, z) of b = 1 + z on (0, 2 pi) x (0, 1) equals 2 pi * 3/2.
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(1150, "integ(): a repeated coordinate is refused, never read as a single integral")
from conatus.expert import CartesianCoordinates, Chebyshev, Domain, Field, RealFourier, integ  # noqa: E402
from conatus.ir.parse import parse_expr  # noqa: E402
from conatus.reference.evaluate import ReferenceEvaluator  # noqa: E402

cs = CartesianCoordinates("x", "z")
x, z = cs.coords
D = Domain(cs, [RealFourier(x, 8, (0, 2 * np.pi), dealias=1), Chebyshev(z, 8, (0, 1), dealias=1)])
b = Field("b", D)
ns = dict(b=b, x=x, z=z)
ev = ReferenceEvaluator(D)
data = np.broadcast_to(1 + ev.grid(z), ev.shape_of(b)).copy()
P = 2 * np.pi
# the iterated integral the text shows, in closed form, for b = 1 + z
EXACT = {"integ(b, x, x)": P * P * (1 + ev.grid(z)), "integ(b, (x, x))": P * P * (1 + ev.grid(z)),
         "integ(b, (x, z), x)": P * P * 1.5, "integ(b, (x,), (x,))": P * P * (1 + ev.grid(z))}
for text, exact in EXACT.items():
    no, out = refused(parse_expr, text, ns)
    if no:
        check("twice" in str(out) and "'x'" in str(out), f"{text}: the refusal does not name x: {out}")
        continue
    got = np.asarray(ev.evaluate(out, {b: data}, {}))
    err = float(np.max(np.abs(np.broadcast_to(got, np.broadcast_shapes(got.shape, np.shape(exact))) - exact)))
    check(err <= 1e-10 * P * P * 2, f"{text} read as {out}: value off the iterated integral by {err:.3g} "
                                    f"(exact max {float(np.max(exact)):.6g})")
# the Python API, same oracle
for coords, exact in {(x, x): P * P * (1 + ev.grid(z)), (x, z, x): P * P * 1.5}.items():
    label = "integ(b, (" + ", ".join(c.name for c in coords) + "))"
    no, out = refused(integ, b, coords)
    if no:
        check("twice" in str(out) and "'x'" in str(out), f"API {label}: the refusal does not name x: {out}")
        continue
    got = np.asarray(ev.evaluate(out, {b: data}, {}))
    err = float(np.max(np.abs(np.broadcast_to(got, np.broadcast_shapes(got.shape, np.shape(exact))) - exact)))
    check(err <= 1e-10 * P * P * 2, f"API {label} returned {out}: value off the iterated integral by {err:.3g}")
got = np.asarray(ev.evaluate(parse_expr("integ(b, x, z)", ns), {b: data}, {}))
check(abs(float(np.ravel(got)[0]) - P * 1.5) <= 1e-12 * P, f"control integ(b, x, z) = {np.ravel(got)[0]!r}, exact {P * 1.5!r}")
passed("repeated coordinates refused in the text and the API; integ(b, x, z) = 3 pi")
