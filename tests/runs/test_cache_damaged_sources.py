""" and C15; security audit of 0.5.0, N2.

C13: a cache source whose state_end.npz was replaced by another valid file (its own
state_start.npz) was served by a cache hit, without a word. C15: a cut or emptied state_end.npz,
or a cut run.json, raised a raw BadZipFile / EOFError / JSONDecodeError from the cached call, and
a cut run.json broke ``cn.runs.find``. N2: an empty, cut or non-zip checkpoint_*.npz made
``cn.io.latest`` raise BadZipFile, which stops a job chain from resuming.

Oracle: the direct run of the same problem without a registry; a cached call must return its
state exactly, whatever was done to the files of the source. Control: an untouched source is a
cache hit."""
import os
import shutil
import warnings

import numpy as np
import pytest

import conatus as cn
import conatus.runs as R

N = 6


def _flip(p):
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0x10
    p.write_bytes(bytes(b))


DAMAGES = {
    "end replaced by start": lambda r: shutil.copy(r.path / "state_start.npz", r.path / "state_end.npz"),
    "end cut to half": lambda r: os.truncate(r.path / "state_end.npz",
                                             os.path.getsize(r.path / "state_end.npz") // 2),
    "end emptied": lambda r: (r.path / "state_end.npz").write_bytes(b""),
    "one bit flipped in end": lambda r: _flip(r.path / "state_end.npz"),
    "run.json cut to half": lambda r: os.truncate(r.path / "run.json",
                                                  os.path.getsize(r.path / "run.json") // 2),
}


def _cached(make):
    s = make()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = s.run(N, record=dict(name="c13"), cache=True)
    return s.X.copy(), r, [str(x.message) for x in w]


@pytest.mark.parametrize("damage", list(DAMAGES))
def test_a_damaged_or_replaced_source_is_recomputed(ks, damage):
    *_, make = ks
    s = make()
    s.run(N)
    direct = s.X.copy()
    _, src, _ = _cached(make)
    DAMAGES[damage](src)
    X, r, msgs = _cached(make)
    assert np.array_equal(X, direct)
    assert not (r.rec.get("cache") or {}).get("hit"), msgs
    if damage != "run.json cut to half":       # a cut record is not found by the index lookup
        assert any("cache source" in m for m in msgs), msgs


def test_control_an_untouched_source_is_a_hit(ks):
    *_, make = ks
    _cached(make)
    _, r, msgs = _cached(make)
    assert (r.rec.get("cache") or {}).get("hit"), msgs
    assert r.rec.get("cache") and R.get(r.rec["reused_from"]).verify_files() is None


def test_a_function_source_with_a_replaced_data_file_is_recomputed():
    f = R.track("c13-fn", cache=True)(lambda a: np.arange(5.0) * a)
    g = R.track("c13-fn-other", cache=True)(lambda a: np.arange(5.0) * a + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(2.0)
        g(2.0)
    a, b = R.find(name="c13-fn")[0], R.find(name="c13-fn-other")[0]
    shutil.copy(b.path / "data.h5", a.path / "data.h5")    # another valid file
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert np.array_equal(f(2.0), np.arange(5.0) * 2.0)
    assert any("cache source" in str(x.message) for x in w), [str(x.message) for x in w]


def test_find_skips_a_damaged_record_with_a_warning(ks):
    *_, make = ks
    _, a, _ = _cached(make)
    with R.track("other"):
        pass
    os.truncate(a.path / "run.json", os.path.getsize(a.path / "run.json") // 2)
    with pytest.warns(R.RegistryReadWarning, match=a.id):
        runs = R.find()
    assert a.id not in [r.id for r in runs] and len(runs) >= 1
    with pytest.raises(cn.errors.OptionError, match="damaged"):
        R.get(a.id)


@pytest.mark.parametrize("bad", ["empty", "cut", "not a zip"])
def test_latest_skips_unreadable_checkpoints(tmp_path, bad):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="b")
    m.scalar("u")
    m.equations("dt(u) = -u")
    sim = m.simulate(8, scheme="RK443", dt=.01).initial(u=1)
    sim.run(steps=2)
    good = tmp_path / "checkpoint_000000002.npz"
    sim.save(good)
    newer = tmp_path / "checkpoint_000000009.npz"
    if bad == "empty":
        newer.write_bytes(b"")
    elif bad == "cut":
        newer.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    else:
        newer.write_text("not a zip file")
    with pytest.warns(UserWarning, match="checkpoint_000000009.npz"):
        assert cn.io.latest(tmp_path) == good
