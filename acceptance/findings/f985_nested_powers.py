"""F985 (hunt 7D d09, 0.1.0-0.5.0): (u**2)**0.5 is |u|, not u.

power() folded (a**m)**n into a**(m*n) for any m, n: (u**2)**0.5, (u**4)**0.25, (u**-2)**-0.5
gave u (rel error 1.08 on sin(x) + 0.3), and the quadratic drag (u**2)**0.5*u became u**2, all
silently. Contract: the nested power is kept unless the fold is an identity. Oracle: numpy |u|.
(u**-2)**-0.5 may also be refused (u**-2 near the zero of u is not finite on the grid), never u.
"""
import numpy as np

from _acceptance import check, describe, is_refusal, passed, start

start(985, "nested powers (u**2)**0.5 = |u|")
import conatus as cn  # noqa: E402

U0 = lambda x: np.sin(x) + 0.3  # noqa: E731
CASES = {"(u**2)**0.5": np.abs, "(u**2)**(1/2)": np.abs, "(u**4)**0.25": np.abs, "(u**-2)**-0.5": np.abs,
         "((u**2)**0.5)*u": lambda v: np.abs(v) * v, "(u**2)**1.5": lambda v: np.abs(v) ** 3,
         "(u**0.5)**2 + 0*u": None}
for rhs, exact in CASES.items():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)))
    m.scalar("u"), m.scalar("w")
    m.equations("dt(u) = 0", f"dt(w) = {rhs}")
    if exact is None:                      # control: (u**0.5)**2 = u where u**0.5 is real
        s = m.simulate(N=32, scheme="RK443", dt=1.0).initial(u=lambda x: np.sin(x) + 1.5)
        s.run(steps=1)
        x = np.ravel(s.coordinate("x"))
        e = float(np.max(np.abs(np.ravel(s.grid("w")) - (np.sin(x) + 1.5))))
        check(e < 1e-12, f"control {rhs}: error {e:.2e}")
        continue
    s = m.simulate(N=32, scheme="RK443", dt=1.0).initial(u=U0)
    try:
        s.run(steps=1)
    except Exception as exc:  # noqa: BLE001  an honest refusal is acceptable, never the value of u
        check(rhs == "(u**-2)**-0.5" and is_refusal(exc), f"{rhs}: {describe(exc)}")
        print(f"  {rhs}: refused ({type(exc).__name__}: u**-2 is not finite enough on the grid)")
        continue
    x = np.ravel(s.coordinate("x"))
    ex = exact(U0(x))
    e = float(np.max(np.abs(np.ravel(s.grid("w")) - ex)) / np.max(np.abs(ex)))
    check(e < 5e-2, f"{rhs}: rel error {e:.2e} vs numpy (0.5.0: about 1, the folded power)")
passed("nested powers kept where the fold is not an identity")
