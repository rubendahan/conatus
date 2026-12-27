"""F1151: a declared number named 'left' turned the wall trace into a trace there.

In a string equation u(z=left) names the wall z = -1; with left = 0.3 in the namespace it was
read as u(z=0.3) without a word (0.5.0 to 0.5.2), and a Parameter named left was refused with a
message about the position's type. Fix: a namespace name equal to a wall keyword, used as a trace
position, is refused with the two readings and the quoted spelling 'left' for the wall.
Oracle: the trace of u = z at the wall is -1 (closed form); control: u(z='left') still gives -1.
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(1151, "trace position: a declared name 'left' never silently replaces the wall")
import conatus.expert as ex  # noqa: E402
from conatus.ir.parse import parse_expr  # noqa: E402
from conatus.reference.evaluate import ReferenceEvaluator  # noqa: E402

cs = ex.CartesianCoordinates("z")
zc = cs["z"]
D = ex.Domain(cs, [ex.Chebyshev(zc, 16, (-1, 1), dealias=1)])
u = ex.Field("u", D)
ev = ReferenceEvaluator(D)
data = np.broadcast_to(ev.grid(zc), ev.shape_of(u)).copy()


def value(e):
    return float(np.ravel(ev.evaluate(e, {u: data}, {}))[0])


for text, left in (("u(z=left)", 0.3), ("interp(u, z, left)", 0.3), ("u(z=left)", ex.Parameter("left", 0.3))):
    no, out = refused(parse_expr, text, dict(u=u, left=left))
    if no:
        check("'left'" in str(out) and "quotes" in str(out), f"{text}: refusal without the quoted fix: {out}")
        continue
    v = value(out)
    check(abs(v + 1) <= 1e-12, f"{text} with left = 0.3 read as {out}: {v:.6g}, the wall trace is -1")
check(abs(value(parse_expr("u(z='left')", dict(u=u, left=0.3))) + 1) <= 1e-12, "control: u(z='left') is not the wall")
check(abs(value(parse_expr("u(z=left)", dict(u=u))) + 1) <= 1e-12, "control: u(z=left) without a declared left")
passed("u(z=left) with a declared left refused; quoted 'left' is the wall")
