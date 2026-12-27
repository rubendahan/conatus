"""F1231: two identical shift-invert calls gave the modes in another order.

SciPy's eigs draws its start vector from the operating system when v0 is not given. The eigenvalues
of s u = u'' - 5 v, s v = v'' + 5 u (Dirichlet) come in pairs -(n pi / 2)^2 +- 5i, at equal distance
from the target 0: the pair came back in either order, and values[0] and order()[0] named another
mode in the next call. Fix: a fixed start vector, and ties in the distance to the target broken by
the imaginary part. Oracle: bitwise identity of eight calls; the closed form, in order.
"""
import numpy as np
from _acceptance import check, passed, start

start(1231, "shift-invert: identical calls return identical bits, in one order")
import conatus as cn  # noqa: E402

m = cn.Model(cn.Box(z=cn.walls(-1, 1)), w=5.0)
m.scalar("u")
m.scalar("v")
m.eigenvalue("s", growth="real")
m.equations("s*u = dz(dz(u)) - w*v", "s*v = dz(dz(v)) + w*u")
m.at("walls", u=0, v=0)
runs = [m.eigenvalues(48, method="shift-invert", target=0.0, n_modes=6) for _ in range(8)]
orders = {tuple(np.sign(r.values.imag).astype(int)) for r in runs}
heads = {int(np.sign(r.values[r.order()[0]].imag)) for r in runs}
same = all(np.array_equal(runs[0].values, r.values) and np.array_equal(runs[0].vectors, r.vectors)
           for r in runs)
check(same, f"8 identical calls: {len(orders)} orders of the values, {len(heads)} different modes "
            "reported first")
lam = -(np.arange(1, 4) * np.pi / 2) ** 2
exact = np.stack([lam + 5j, lam - 5j], 1).ravel()
err = float(np.abs(runs[0].values / exact - 1).max())
check(err < 1e-10, f"values {runs[0].values} against {exact} (in order)")
passed(f"bitwise equal, closed form in order to {err:.0e}")
