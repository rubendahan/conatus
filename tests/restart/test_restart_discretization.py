"""A checkpoint written under one NCC truncation (``ncc_cutoff``) restarted
silently under another with RK222 and SBDF2 (no multistep history to compare): the continued
run was 3.2e-4 away from the uninterrupted one, no warning. CNAB2 was refused only because its
history holds L X.

Oracle: the uninterrupted run with the writer's options (bit for bit for an accepted restart),
and the size of the change the option makes on a full run (so an accepted restart under another
option would be a silent change of that size)."""
import json
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import OptionError

SCHEMES = ("RK222", "SBDF2", "CNAB2", "RK443")


def _build(scheme, kappa=0.05, **kw):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), kappa=kappa)
    m.scalar("T")
    m.given(U=lambda z: np.exp(2 * z))
    m.equations("dt(T) - kappa*dz(dz(T)) + U*dz(T) = 0")
    m.at("bottom", "T = 1")
    m.at("top", "T = 0")
    sim = m.simulate(32, scheme=scheme, dt=2e-3, **kw)
    sim.initial(T=lambda z: 1 - z + 0.3 * np.sin(np.pi * z))
    return sim


def _grid(sim):
    return np.array(sim.grid("T"))


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("writer, reader", [({}, {"ncc_cutoff": 1e-2}),
                                            ({"ncc_cutoff": 1e-2}, {}),
                                            ({"ncc_cutoff": 1e-4}, {"ncc_cutoff": 1e-2})])
def test_restart_under_another_ncc_cutoff_is_refused(tmp_path, scheme, writer, reader):
    a, b = _build(scheme, **writer), _build(scheme, **reader)
    a.run(steps=40)
    b.run(steps=40)
    assert np.abs(_grid(a) - _grid(b)).max() > 1e-7      # the option changes the numbers
    base = _build(scheme, **writer)
    base.run(steps=20)
    ck = str(tmp_path / "ck.h5")
    base.save(ck)
    with pytest.raises(OptionError, match="ncc_cutoff"):
        _build(scheme, **reader).restart(ck)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_control_same_options_continue_bit_for_bit(tmp_path, scheme):
    ref = _build(scheme, ncc_cutoff=1e-2)
    ref.run(steps=40)
    base = _build(scheme, ncc_cutoff=1e-2)
    base.run(steps=20)
    ck = str(tmp_path / "ck.h5")
    base.save(ck)
    sim = _build(scheme, ncc_cutoff=1e-2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.restart(ck)
    sim.run(steps=20)
    assert np.array_equal(_grid(sim), _grid(ref))


@pytest.mark.parametrize("scheme", ("RK222", "SBDF2"))
def test_operator_digest_refuses_without_the_options_record(tmp_path, scheme):
    """A checkpoint without the options record (as written before 0.5.1) is still refused: the
    mass matrix and linear operator digests are compared for every scheme."""
    base = _build(scheme)
    base.run(steps=20)
    ck = tmp_path / "ck.npz"
    base.save(str(ck))
    with np.load(ck, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    meta.pop("discretization")
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez(ck, **arrays)
    with pytest.raises(OptionError, match="other operators"):
        _build(scheme, ncc_cutoff=1e-2).restart(str(ck))


def test_control_an_allowed_parameter_change_still_continues(tmp_path):
    base = _build("RK222")
    base.run(steps=20)
    ck = str(tmp_path / "ck.h5")
    base.save(ck)
    sim = _build("RK222", kappa=0.07)
    sim.restart(ck, allow=("kappa",))
    sim.run(steps=5)
    assert np.isfinite(_grid(sim)).all()
