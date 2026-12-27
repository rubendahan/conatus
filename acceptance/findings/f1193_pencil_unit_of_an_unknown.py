"""F1193 (7B-10): Orr-Sommerfeld-Squire with v in unit 1e-12 was refused as a
singular pencil in 0.5.0; 0.5.1 fixed it.

Re = 1e4, alpha = 1, beta = 1 (k^2 = 2) in (v, eta), v = V/a. Oracle: the eigenvalues with a = 1, to
1e-10 relative for the leading mode found by both.
"""
import warnings

from _acceptance import check, passed, start

start(1193, "regularity of a pencil in any unit of an unknown")
import conatus as cn  # noqa: E402


def lead(av, ae):
    m = cn.Model(cn.Box(y=cn.walls(-1, 1)), Re=1e4, alpha=1.0, k2=2.0)
    m.scalar("V")
    m.scalar("E")
    m.given(U=lambda y: 1 - y**2)
    m.eigenvalue("c", growth="imag")
    v, e = f"(V/{av!r})", f"(E/{ae!r})"
    m.equations(f"(dy(dy(dy(dy({v})))) - 2*k2*dy(dy({v})) + k2**2*{v})/(1j*alpha*Re) "
                f"- U*(dy(dy({v})) - k2*{v}) + dy(dy(U))*{v} + c*(dy(dy({v})) - k2*{v}) = 0",
                f"(dy(dy({e})) - k2*{e})/(1j*alpha*Re) - U*{e} + c*{e} = dy(U)*{v}")
    m.at("walls", "V = 0", "dy(V) = 0")
    m.at("walls", E=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.eigenvalues(64, drift=96, drift_tol=1e-6)
    return complex(r.values[r.order()[0]])


ref = lead(1.0, 1.0)
for av, ae in ((1e-12, 1.0), (1e12, 1.0), (1.0, 1e-12), (1.0, 1e12)):
    try:
        s = lead(av, ae)
    except Exception as err:  # noqa: BLE001 -- the refusal is the finding
        check(False, f"v in {av:g}, eta in {ae:g}: {type(err).__name__}")
    check(abs(s - ref) < 1e-10 * abs(ref), f"v in {av:g}, eta in {ae:g}: {abs(s - ref) / abs(ref):.1e}")
passed(f"leading mode {ref:.8f} in five unit systems")
