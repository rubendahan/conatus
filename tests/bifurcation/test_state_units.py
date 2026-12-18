"""Units of the corrector residual scale (bifurcation/driver.py state_units).

A state that is zero up to rounding of the other entries of z0 (parameters, κ, T) is zero: its units
are the predictor step scale ds_max (decision D7), never 1 and never the rounding noise. rnd4 (job 173429): a Hopf point at x = 9e-18 beside b2 = -1 took
units 1e-17 and the codim-2 Hopf curve from the Bogdanov-Takens example was refused at its start
("starting point is not converged: |H|/scale = 2.50e-01"); see test_bogdanov_takens_curves."""
import numpy as np

from conatus.bifurcation.driver import state_units


def test_state_at_rounding_of_the_parameters_takes_the_step_scale():
    z0 = np.array([9.29e-18, 0.0, 1.0, 9.36e-18, -1.0])      # x, y, κ, b1, b2
    u = state_units(z0, 2, n_par=2, par_floor=0.1)
    assert np.array_equal(u[:2], [0.1, 0.1])
    assert np.array_equal(u[2:], [1.0, 0.1, 1.0])


def test_exact_zero_state_takes_the_step_scale():
    u = state_units(np.array([0.0, 0.0, 2.0]), 2, n_par=1, par_floor=0.5)
    assert np.array_equal(u, [0.5, 0.5, 2.0])
    # a step scale of 1e-3 is the unit, not 1 (D7)
    u = state_units(np.array([0.0, 0.0, 2.0]), 2, n_par=1, par_floor=1e-3)
    assert np.array_equal(u, [1e-3, 1e-3, 2.0])


def test_zero_state_without_a_step_scale_is_not_judged():
    import pytest

    from conatus.errors import OptionError
    with pytest.raises(OptionError, match="cannot be judged"):
        state_units(np.array([0.0, 0.0, 2.0]), 2)


def test_small_but_genuine_state_keeps_its_size():
    # state units 1e-12 with parameters of order 1 (f932, f933): far above rounding, kept
    z0 = np.array([3e-12, 1e-12, 0.0, 1.0])
    u = state_units(z0, 3, n_par=1, par_floor=0.1)
    assert np.allclose(u, [3e-12, 1e-12, 3e-12, 1.0])


def test_component_at_rounding_of_the_state_takes_the_state_size():
    z0 = np.array([1.0, 1e-23, 0.5])
    u = state_units(z0, 2, n_par=1, par_floor=0.1)
    assert np.allclose(u, [1.0, 1.0, 0.5])


def test_small_state_beside_a_large_parameter_keeps_its_size_when_converged():
    # x' = p - P0 (x / k)^2 at x = k, p = P0: x = 1e-6 is at rounding level of p = 1e10 but is
    # the solution; ds_max units there accepted uncorrected points (error 4e-3)
    P0, k = 1e10, 1e-6
    H = lambda z: np.array([z[1] - P0 * (z[0] / k) ** 2])            # noqa: E731
    Hz = lambda z: np.array([[-2 * P0 * z[0] / k ** 2, 1.0]])          # noqa: E731
    z0 = np.array([k, P0])
    u = state_units(z0, 1, n_par=1, par_floor=1e9, check=(H, Hz, 1e-9))
    assert np.array_equal(u, [k, P0])
    # without the check, or when the start does not converge in its own size, it is zero
    assert np.array_equal(state_units(z0, 1, n_par=1, par_floor=1e9), [1e9, P0])
    assert np.array_equal(state_units(np.array([1.5 * k, P0]), 1, n_par=1, par_floor=1e9,
                                      check=(H, Hz, 1e-9)), [1e9, P0])
