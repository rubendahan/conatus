"""Lot (r051an-1, found by D0.1): native no-slip Stokes on cn.Disk at (Nphi, N) = (256, 64)
was refused with a bare RankError "[m=126] structurally singular IVP pencil".

Cause: the disk truncation N - |m|//2 leaves ONE radial coefficient
per component in the groups m = 2N - 2 and 2N - 1 (126, 127 at N = 64); there the velocity, the
pressure, the wall rows and the divergence cannot all be matched (structural rank 4 of 5: the wall
row of the second component is unmatched). Every group with two or more coefficients is regular.
Dedalus 3.0.5 fails on the same shapes (256, 64) and (64, 16) with "Factor is exactly singular", so
the refusal is honest; it now says why and which shapes work: Nphi <= 4 (N - 1), or N >= Nphi/4 + 1.

Oracle: the structure counted by hand above, and the shapes the message proposes, which build.
"""
import numpy as np
import pytest

import conatus as cn
from conatus.discretize import discretize
from conatus.errors import RankError


def _stokes(N):
    m = cn.Model(cn.Disk(1.0), name="disk stokes", nu=1e-3)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at("wall", u=0)
    return m


def test_ivp_refusal_names_the_truncation_and_the_shapes():
    with pytest.raises(RankError) as e:
        _stokes((64, 16)).simulate(N=(64, 16), scheme="RK222", dt=0.0625)
    msg = str(e.value) + " " + str(e.value.fix)
    assert ("m=30" in msg or "m = 30" in msg) and "1 radial coefficient" in msg, msg
    assert "Nphi <= 60" in msg and "N >= 17" in msg, msg


def test_plan_check_refusal_names_the_truncation():
    comp = _stokes((64, 16)).compile((64, 16))
    with pytest.raises(RankError) as e:
        discretize(comp.problem).check()
    assert "1 radial coefficient" in (e.value.why or ""), e.value.why
    assert "Nphi <= 60" in (e.value.fix or ""), e.value.fix


@pytest.mark.parametrize("N", [(60, 16), (64, 17)])
def test_proposed_shapes_build_and_step(N):
    sim = _stokes(N).simulate(N=N, scheme="RK222", dt=0.0625)
    sim.initial(u=lambda phi, r: np.array([1e-3 * (1 - r * r) * np.cos(phi), 0 * phi + 0 * r]))
    sim.run(steps=2)
    assert np.isfinite(np.abs(sim.plan.to_grid("u", sim.coeffs("u"))).max())


def test_scalar_diffusion_top_groups_are_not_refused():
    """Control: one radial coefficient is enough for a scalar with one wall row."""
    m = cn.Model(cn.Disk(1.0), name="disk diffusion", kappa=1e-2)
    m.scalar("b")
    m.equations("dt(b) - kappa*lap(b) = 0")
    m.at("wall", b=0)
    sim = m.simulate(N=(64, 16), scheme="RK222", dt=0.01)
    sim.initial(b=lambda phi, r: (1 - r * r) * (1 + 0.1 * np.cos(3 * phi)))
    sim.run(steps=2)
    assert np.isfinite(np.abs(sim.plan.to_grid("b", sim.coeffs("b"))).max())
