"""reproduce(): the verdict "bit-for-bit identical" is checked by a comparison outside reproduce()
(health map 09/12, row "Run registry, compare, reproduce": "reproduce() judges its own
result" row 36).

Oracle in the tests: the stored files read here with h5py / numpy.load and the expected numbers
computed here with NumPy, compared byte for byte. Fault injection: with the comparison of loaded
values (``_same``) made to always answer "identical", a changed stored byte is still reported
(the digest comparison of ``conatus.runs._digests`` is a second route, not the same code).
"""
import warnings

import h5py
import numpy as np
import pytest

import conatus.runs as R
import conatus.runs.integrations as I
from conatus.runs._digests import ReproduceDisagreementWarning


def produce(n: int, scale: float):
    """Every kind of stored return: float64, complex, int, bool, F-ordered, 0-d, NumPy scalar,
    Python scalars."""
    x = np.linspace(0.0, 1.0, n)
    return {"y": np.sin(scale * x), "z": np.exp(1j * scale * x), "i": np.arange(n, dtype=np.int32),
            "b": x > 0.5, "f": np.asfortranarray(np.outer(x, x[:3])), "zero_d": np.asarray(scale),
            "s32": np.float32(scale) / np.float32(3), "py": scale / 7, "label": "ok", "k": n}


def _expected_bytes(n, scale):
    return {k: np.ascontiguousarray(np.asarray(v)).tobytes() for k, v in produce(n, scale).items()
            if isinstance(v, (np.ndarray, np.generic))}


def _h5_bytes(run):
    """The last snapshot of every stored field, read straight from data.h5 (test oracle)."""
    out = {}
    with h5py.File(run.path / "data.h5", "r") as h5:
        for k in h5["fields"]:
            g = h5["fields"][k]
            last = sorted(g.keys(), key=int)[-1]
            out[k] = np.ascontiguousarray(g[last][()]).tobytes()
    return out


def _flip_one_bit(run, field):
    with h5py.File(run.path / "data.h5", "r+") as h5:
        g = h5["fields"][field]
        d = g[sorted(g.keys(), key=int)[-1]]
        a = d[()].copy()
        a.view(np.uint8).reshape(-1)[3] ^= 1
        d[...] = a


def test_identical_is_confirmed_by_the_stored_bytes():
    f = R.track("rep_ind")(produce)
    f(9, 2.5)
    run = R.find(name="rep_ind")[0]
    # oracle: the stored bytes are those computed here
    assert _h5_bytes(run) == _expected_bytes(9, 2.5)
    rep = run.reproduce(fn=produce)
    assert rep.identical
    ind = rep.details["independent check"]
    assert ind.count("identical") == 2 and "DIFFERENT" not in ind
    assert _h5_bytes(rep.new) == _expected_bytes(9, 2.5)


def test_a_changed_stored_byte_is_reported_by_both_comparisons():
    f = R.track("rep_ind2")(produce)
    f(9, 2.5)
    run = R.find(name="rep_ind2")[0]
    _flip_one_bit(run, "y")
    assert _h5_bytes(run)["y"] != _expected_bytes(9, 2.5)["y"]     # oracle: it does differ
    with warnings.catch_warnings():
        warnings.simplefilter("error", ReproduceDisagreementWarning)
        rep = run.reproduce(fn=produce, record=False)
    assert not rep.identical and 0 < rep.max_abs_diff < 1e-10
    assert "DIFFERENT in /y" in rep.details["independent check"]


def test_the_second_comparison_does_not_rely_on_the_first(monkeypatch):
    """Fault injection: ``_same`` always says identical (the failure mode of a verdict computed
    by the code under test). The digest comparison still reports the changed byte, the report is
    not identical, and the disagreement is warned."""
    f = R.track("rep_ind3")(produce)
    f(9, 2.5)
    run = R.find(name="rep_ind3")[0]
    _flip_one_bit(run, "z")
    monkeypatch.setattr(I, "_same", lambda a, b: (True, 0.0))
    with pytest.warns(ReproduceDisagreementWarning, match="disagree"):
        rep = run.reproduce(fn=produce, record=False)
    assert not rep.identical
    assert "DIFFERENT in /z" in rep.details["independent check"]


def test_container_type_and_scalar_type_enter_the_digests(monkeypatch):
    """A tuple stored and a list produced, or 2 against 2.0, are not identical for the digests
    either (each comparison checked alone through the other being forced to agree)."""
    from conatus.runs import _digests as C
    a = C.value_digests((np.arange(3), 2))
    assert C.compare_digests(a, C.value_digests([np.arange(3), 2]), "t")[0] is False
    assert C.compare_digests(a, C.value_digests((np.arange(3), 2.0)), "t")[0] is False
    assert C.compare_digests(a, C.value_digests((np.arange(3, dtype=np.int32), 2)), "t")[0] is False
    assert C.compare_digests(a, C.value_digests((np.arange(3).reshape(3, 1), 2)), "t")[0] is False
    assert C.compare_digests(a, C.value_digests((np.arange(3), 2)), "t")[0] is True


def test_ivp_reproduce_checked_against_the_npz_files(ks):
    *_, make = ks
    s = make()
    run = s.run(20, record=dict(name="ivp_ind"))
    ref_end = dict(np.load(run.path / "state_end.npz", allow_pickle=False))
    # oracle: the stored end state is the state the solver holds (bytes)
    assert ref_end["X"].tobytes() == np.ascontiguousarray(s.X).tobytes()
    rep = R.get(run.id).reproduce(make())
    assert rep.identical
    assert rep.details["independent check"].count("identical") == 2
    new_end = dict(np.load(rep.new.path / "state_end.npz", allow_pickle=False))
    assert new_end["X"].tobytes() == ref_end["X"].tobytes()
    # one changed bit in the recorded end state: both comparisons say so
    p = run.path / "state_end.npz"
    arrays = dict(np.load(p, allow_pickle=False))
    arrays["X"] = arrays["X"].copy()
    arrays["X"].view(np.uint8)[5] ^= 1
    np.savez(p, **arrays)
    rep2 = R.get(run.id).reproduce(make(), record=False)
    assert not rep2.identical and "DIFFERENT in X" in rep2.details["independent check"]
