"""F1202: optimal_gain on a pipe raised a bare AttributeError.

The exact energy Gram exists for Cartesian domains only. On a pipe, optimal_gain, resolvent, h2_norm
and hinf_norm stopped with "'PolarPlan' object has no attribute 'layout'". Now a typed refusal that
says where the methods run. Control: eigenvalues on the same pipe (Meseguer & Trefethen 2003).
"""
import importlib.util
import warnings

import numpy as np
from _acceptance import check, passed, refused, start

start(1202, "energy methods refuse a curvilinear geometry with a typed error")
import conatus as cn  # noqa: E402
from conatus.errors import ConatusError  # noqa: E402

warnings.simplefilter("ignore")
lin = cn.problems.native.pipe_evp(k=1.0, Re=1000.0)
v = lin.eigenvalues((8, 32, 4), m=1, kz=1.0).values
err = float(np.min(np.abs(v - (-0.0708640053 - 0.8467498288j))))
check(err < 1e-8, f"control: centre mode off by {err:.1e}")
calls = {"optimal_gain": dict(t0=0.0, T=1.0, steps=10, scheme="RK222"),
         "resolvent": dict(omega=0.1, convention="exp(-i omega t)", n_modes=1)}
if importlib.util.find_spec("conatus.nonmodal.resolvent") is None:       # not in the published package
    del calls["resolvent"]
for name, kw in calls.items():
    no, out = refused(getattr(lin, name), (8, 12, 4), m=1, kz=1.0, **kw)
    check(no and isinstance(out, ConatusError), f"{name}: {type(out).__name__}: {out}")
passed("typed refusals")
