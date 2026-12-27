"""User pointwise functions (m.function) on the GPU backend: the function receives CuPy arrays on
the device (never a silent host round trip), and the GPU run agrees with the CPU run to rounding
amplified by the dynamics. explain() of the GPU solver is recorded (the fused RHS paths do not
compile user functions: F then goes through the CuPy evaluator, declared there). Skipped
without a GPU ."""
import numpy as np
import pytest

import conatus as cn
from conatus.runtime import cuda

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not cuda.available(), reason="no CUDA device on this node")]


_SEEN: set = set()


def _h(a):                                      # Allen-Cahn-type reaction, array-generic
    _SEEN.add(type(a).__module__.split(".")[0])
    return a ** 3 / (1 + a ** 2)


def _dh(a):
    return a ** 2 * (3 + a ** 2) / (1 + a ** 2) ** 2


def _run(backend, seen):
    # one function object for both runs: a name registered twice with two different callables is
    # refused (pointwise(): "a name means one thing")
    _SEEN.clear()
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), name="reaction-diffusion")
    m.scalar("u")
    m.function("h", _h, derivative=_dh)
    m.equations("dt(u) - 0.1*lap(u) = u - h(u)")
    m.at("walls", u=0)
    sim = m.simulate((16, 24), scheme="RK443", dt=1e-3, backend=backend)
    sim.initial(u=lambda x, z: np.sin(np.pi * z) * (1 + 0.5 * np.cos(x)))
    sim.run(steps=200)
    seen |= _SEEN
    return np.asarray(sim.grid("u")), sim.solver.explain()


def test_user_function_on_gpu_matches_cpu():
    seen_cpu, seen_gpu = set(), set()
    u_cpu, _ = _run("cpu", seen_cpu)
    u_gpu, why = _run("cuda", seen_gpu)
    print(why)
    assert seen_cpu == {"numpy"}
    assert seen_gpu == {"cupy"}, f"the user function received {seen_gpu} on the GPU backend"
    # 200 RK443 steps of a smooth, dissipative problem: rounding-level agreement (the CPU
    # self-sensitivity of such runs is ~1e-15; same bound as the Chebyshev families test)
    d = np.max(np.abs(u_gpu - u_cpu)) / np.max(np.abs(u_cpu))
    assert d < 1e-12, d


def test_user_function_in_a_disk_on_gpu_matches_cpu():
    """The disk evaluator passed the CuPy result of the user function to numpy.asarray."""
    def run(backend):
        m = cn.Model(cn.Disk(1.0), name="disk reaction-diffusion")
        m.scalar("u")
        m.function("h", _h, derivative=_dh)
        m.equations("dt(u) - 0.1*lap(u) = u - h(u)")
        m.at("wall", u=0)
        sim = m.simulate((8, 16), scheme="RK443", dt=1e-3, backend=backend)
        sim.initial(u=lambda r: 1 - r ** 2)
        sim.run(steps=100)
        return np.asarray(sim.grid("u"))
    a, b = run("cpu"), run("cuda")
    assert np.max(np.abs(a - b)) < 1e-12 * np.max(np.abs(a))


def test_integer_user_function_in_a_disk_on_gpu_matches_the_float_one():
    """K returns int64 on the device: K(u)**2 = 1e20 wraps around unless its values become floats."""
    def run(backend, dtype):
        m = cn.Model(cn.Disk(1.0), name="disk with a threshold")
        m.scalar("u")
        m.function("K", lambda a: (a > -1).astype(dtype) * 10 ** 10)
        m.equations("dt(u) - lap(u) = 1e-20*K(u)**2")
        m.at("wall", u=0)
        sim = m.simulate((8, 16), scheme="RK222", dt=1e-3, backend=backend)
        sim.initial(u=lambda r: 0 * r)
        sim.run(steps=20)
        return np.asarray(sim.grid("u"))
    a, b = run("cpu", "float64"), run("cuda", "int64")
    assert np.max(np.abs(a)) > 0.01 and np.max(np.abs(a - b)) < 1e-12
