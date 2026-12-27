"""A user pointwise function in a disk right-hand side keeps the array module of the grid
values. On the CUDA backend the evaluator passed the CuPy result to numpy.asarray, which CuPy
refuses. Here, without a GPU, an array type that refuses the same implicit conversion stands for
CuPy; the run on a device is in tests/model/test_pointwise_function_gpu.py."""
import types

import numpy as np

import conatus as cn
from conatus.discretize import polar_eval, sphere_eval


class DeviceArray:
    """The part of a CuPy array this path touches: no implicit conversion to NumPy."""

    def __init__(self, a):
        self.a = a

    def __array__(self, *args, **kw):
        raise TypeError("Implicit conversion to a NumPy array is not allowed")


FAKE = types.SimpleNamespace(asarray=lambda a: a if isinstance(a, DeviceArray) else DeviceArray(np.asarray(a)))


def _evaluated(module, cls, monkeypatch, wrap):
    """The value of h(u) from ``cls._ev_function`` with grid values on the fake device."""
    x = types.SimpleNamespace(func="h", args=(None,), domain=None,
                              numpy_func=lambda g: DeviceArray(g.a ** 2))
    monkeypatch.setattr(module.E, "is_user_function", lambda name: True)
    monkeypatch.setattr(module, "array_module", lambda *a: FAKE)
    grid = wrap(DeviceArray(np.array([1.0, -2.0])))
    host = types.SimpleNamespace(_ev=lambda *a: None, _grid=lambda v: grid, _real_scalar=lambda g, x: g)
    return cls._ev_function(host, x, {}, {}).g


def test_disk_keeps_a_device_result(monkeypatch):
    out = _evaluated(polar_eval, polar_eval.PolarEvaluator, monkeypatch, lambda g: polar_eval._G(g, None, 0))
    assert isinstance(out, DeviceArray) and out.a.tolist() == [1.0, 4.0]


def test_sphere_keeps_a_device_result(monkeypatch):
    out = _evaluated(sphere_eval, sphere_eval.SphereEvaluator, monkeypatch,
                     lambda g: sphere_eval.GridValue(g, None, 0))
    assert isinstance(out, DeviceArray) and out.a.tolist() == [1.0, 4.0]


def test_disk_user_function_on_the_cpu_equals_the_polynomial():
    """h(u) = u**3 as a user function and written out: the same run."""
    def run(rhs, user):
        m = cn.Model(cn.Disk(1.0))
        m.scalar("u")
        if user:
            m.function("cube_ev53", lambda a: a ** 3, derivative=lambda a: 3 * a ** 2)
        m.equations(f"dt(u) - lap(u) = -{rhs}")
        m.at("wall", u=0)
        sim = m.simulate((8, 12), scheme="RK222", dt=1e-3)
        sim.initial(u=lambda r: 1 - r ** 2)
        sim.run(steps=20)
        return np.asarray(sim.grid("u"))
    a, b = run("cube_ev53(u)", True), run("u**3", False)
    assert np.max(np.abs(a - b)) < 1e-13 and np.max(np.abs(b)) > 0.5
