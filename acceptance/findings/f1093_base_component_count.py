"""F1093 (hunt 9A R5), loud untyped failure: on Box(x, y), m.linearize(about={u: lambda y: (U, 0*y,
0*y)}).optimal_gain(...) raised a bare NumPy ValueError ("operands could not be broadcast together ...
(3,1,48) and requested shape (2,1,48)"). Pass: a typed refusal (ConatusError) that names the counts; two
components are accepted."""
import numpy as np
from _acceptance import check, passed, refused, start

start(1093, "a base state with the wrong number of components is a typed refusal")
import conatus as cn  # noqa: E402

m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), name="P", Re=100.0)
u = m.velocity("u")
m.pressure("p")
m.equations("dt(u) - lap(u)/Re + grad(p) = -u@grad(u)", "div(u) = 0")
m.at("walls", u=0)


def gain(base):
    return m.linearize(about={u: base}, base_residual="accept").optimal_gain(16, k=1.0, t0=0.0, T=1.0, steps=50,
                                                                             scheme="RK443")


r, e = refused(gain, lambda y: (1 - y * y, 0 * y, 0 * y))
check(r and "3" in str(e) and "2" in str(e), f"3 components on a 2-D box: {e!r}")
r, g = refused(gain, lambda y: (1 - y * y, 0 * y))
check(not r and g.G > 0, "2 components refused")
passed("3 components on a 2-D box: typed refusal naming the counts; 2 components accepted")
