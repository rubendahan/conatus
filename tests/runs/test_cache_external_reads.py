"""A cached function (``@cn.runs.track(cache=True)``) that reads external state
through conatus's own readers (``cn.io.read``, ``cn.io.latest``, ``cn.runs.find``,
``sim.restart``), a file-system query (``loadmat``, ``memmap``, ``getsize``, ``stat``,
``listdir``, ``exists``, ``glob``) or the state of the process (``sys.argv``, ``os.getcwd``,
``os.getpid``) came back from the cache after that state changed, with the first value.

Oracle: the same body called directly (no decorator) after the change. A cached call must equal
it. Control: a pure function of its argument is still served from the cache."""
import glob
import os
import sys
import warnings
from os.path import getsize as size_of            # an alias the name scan cannot see
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import scipy.io as sio

import conatus as cn
import conatus.runs as R
from conatus.io._identity import Undeclared, callable_identity, observe_reads


def _sim(amp, steps=5):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), kappa=1.0)
    m.scalar("T")
    m.equations("dt(T) - kappa*dz(dz(T)) = 0")
    m.at("walls", "T = 0")
    sim = m.simulate(16, scheme="RK222", dt=1e-3)
    sim.initial(T=lambda z: amp * np.sin(np.pi * z))
    return sim


def b_io_read(path):
    return float(cn.io.read(path).tasks["T"][-1].max())


def b_io_latest(d):
    return str(cn.io.latest(d).name)


def b_runs_find(name):
    return len(cn.runs.find(name=name))


def b_restart(path):
    s = _sim(0.0)
    s.restart(path)
    return float(np.abs(s.grid("T")).max())


def b_loadmat(path):
    return float(scipy.io.loadmat(path)["a"].ravel()[0])


def b_loadmat_alias(path):
    return float(sio.loadmat(path)["a"].ravel()[0])


def b_memmap(path):
    return float(np.memmap(path, dtype=float, mode="r")[0])


def b_getsize(path):
    return int(os.path.getsize(path))


def b_getsize_alias(path):
    return int(size_of(path))


def b_stat(path):
    return int(Path(path).stat().st_size)


def b_listdir(d):
    return sorted(os.listdir(d))


def b_exists(path):
    return bool(Path(path).exists())


def b_glob(d):
    return len(glob.glob(d + "/*"))


def b_argv(i):
    return str(sys.argv[i])


def b_cwd(i):
    return os.getcwd() + str(i)


def b_mime(path):
    # a standard-library reader whose name no list holds: seen when it opens the file
    import netrc
    return sorted(netrc.netrc(path).hosts)


def _prepare(tmp, v):
    sim = _sim(float(v))
    sim.output(str(tmp / "out.h5"), tasks=["T"], every=1, mode="w")
    sim.run(steps=5)
    sim.save(str(tmp / "ck.h5"))
    s2 = _sim(float(v), steps=5 * v)
    s2.run(steps=5 * v)
    (tmp / "chk").mkdir(exist_ok=True)
    s2.save(str(tmp / "chk" / f"checkpoint_{5 * v:06d}.h5"))
    with R.track("marker"):
        pass
    scipy.io.savemat(str(tmp / "a.mat"), {"a": np.array([float(v)])})
    np.array([float(v)]).tofile(str(tmp / "a.bin"))
    (tmp / "a.txt").write_text("x" * (10 * v))
    (tmp / "dirl").mkdir(exist_ok=True)
    (tmp / "dirl" / f"f{v}").write_text("x")
    (tmp / "hosts.netrc").write_text(f"machine host{v} login a password b\n")
    if v == 2:
        (tmp / "later").write_text("x")


CASES = [("cn.io.read", b_io_read, "out.h5"), ("cn.io.latest", b_io_latest, "chk"),
         ("cn.runs.find", b_runs_find, "marker"), ("sim.restart", b_restart, "ck.h5"),
         ("scipy.io.loadmat", b_loadmat, "a.mat"), ("sio.loadmat", b_loadmat_alias, "a.mat"),
         ("np.memmap", b_memmap, "a.bin"), ("os.path.getsize", b_getsize, "a.txt"),
         ("getsize alias", b_getsize_alias, "a.txt"), ("Path.stat", b_stat, "a.txt"),
         ("os.listdir", b_listdir, "dirl"), ("Path.exists", b_exists, "later"),
         ("glob.glob", b_glob, "dirl"), ("netrc.netrc", b_mime, "hosts.netrc")]


def test_cached_readers_follow_the_external_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _prepare(tmp_path, 1)

    def arg(a):
        return a if a == "marker" else str(tmp_path / a)
    tracked = {name: R.track("c7-" + body.__name__, cache=True)(body) for name, body, _ in CASES}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, _, a in CASES:
            tracked[name](arg(a))
            tracked[name](arg(a))
        _prepare(tmp_path, 2)
        stale = {}
        for name, body, a in CASES:
            got, want = tracked[name](arg(a)), body(arg(a))
            if got != want:
                stale[name] = (got, want)
    assert not stale, f"stale cache hits: {stale}"


@pytest.mark.parametrize("body", [b_argv, b_cwd])
def test_process_state_has_no_identity(body):
    with pytest.raises(Undeclared):
        callable_identity(body)


def test_registry_query_through_a_module_chain_is_named():
    with pytest.raises(Undeclared, match=r"cn\.runs\.find"):
        callable_identity(b_runs_find)


def test_a_library_read_under_an_unknown_name_is_not_a_cache_source(tmp_path):
    p = tmp_path / "hosts.netrc"
    p.write_text("machine host1 login a password b\n")
    callable_identity(b_mime)                     # the static scan does not see it ...
    f = R.track("c7-mime", cache=True)(b_mime)
    with pytest.warns(R.CacheReuseWarning, match="not stored as a cache source"):
        assert f(str(p)) == ["host1"]
    p.write_text("machine host2 login a password b\n")
    with warnings.catch_warnings(record=True) as seen:   # ... the run did: no hit
        warnings.simplefilter("always")
        assert f(str(p)) == ["host2"]
    assert not [w for w in seen if "cache hit" in str(w.message)]


def _pure(x):
    return float(np.sqrt(x)) + len(str(x))


def test_control_a_pure_function_is_still_served_from_the_cache():
    f = R.track("c7-pure", cache=True)(_pure)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert f(4.0) == f(4.0) == 2.0 + 3
    msgs = [str(w.message) for w in seen]
    assert any("cache hit" in m for m in msgs), msgs
    assert not any("cache not used" in m or "not stored" in m for m in msgs), msgs


def test_observer_ignores_writes_and_code(tmp_path):
    with observe_reads() as seen:
        (tmp_path / "w.txt").write_text("x")      # a write: an output
        import json                               # noqa: F401 -- an import reads code only
    assert seen.reads == []
    with observe_reads() as seen:
        (tmp_path / "w.txt").read_text()
    assert len(seen.reads) == 1 and "w.txt" in seen.reads[0]


# GPT numerical review of 0.5.0, GL11: a bound method held in a global or closure (``data.sum``,
# ``spline.__call__``) was identified by its library and name alone, so a changed receiver kept
# the cache key and the old value came back. Oracles: 1 + 2 = 3 then 10 + 20 = 30; the spline
# interpolating 1 + 2 x is 2 at x = 0.5, 4 once its coefficients are doubled.
GL11_DATA = np.array([1.0, 2.0])
GL11_TOTAL = GL11_DATA.sum


def _gl11_bound_total():
    return float(GL11_TOTAL())


def _gl11_spline_caller(interpolate):
    def from_bound_spline():
        return float(interpolate(0.5))
    return from_bound_spline


def test_gl11_a_changed_receiver_of_a_bound_method_is_not_served_from_the_cache():
    from scipy.interpolate import CubicSpline
    spline = CubicSpline([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])
    body_spline = _gl11_spline_caller(spline.__call__)
    f_arr = R.track("gl11-array", cache=True)(_gl11_bound_total)
    f_spl = R.track("gl11-spline", cache=True)(body_spline)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert f_arr() == 3.0 and f_arr() == 3.0
        assert f_spl() == pytest.approx(2.0)
        old = GL11_DATA.copy()
        try:
            GL11_DATA[:] = [10.0, 20.0]
            spline.c[:] *= 2
            assert f_arr() == 30.0
            assert f_spl() == pytest.approx(4.0)
        finally:
            GL11_DATA[:] = old
    # the identity holds the receiver: the array's content, the spline as undeclared state
    ident = callable_identity(GL11_TOTAL)
    assert "self" in ident and "data" in ident["self"]
    with pytest.raises(Undeclared, match="bound object"):
        callable_identity(spline.__call__)


def test_gl11_reproduce_sees_the_changed_receiver():
    f = R.track("gl11-repro", cache=False)(_gl11_bound_total)
    old = GL11_DATA.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f()
        run = R.find(name="gl11-repro")[0]
        try:
            GL11_DATA[:] = [10.0, 20.0]
            rep = run.reproduce(fn=_gl11_bound_total, record=False)
        finally:
            GL11_DATA[:] = old
    assert rep.details["dependencies_changed"] is True
    assert rep.code_identical is False
