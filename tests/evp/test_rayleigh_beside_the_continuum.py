"""Rayleigh's equation (U - c)(v'' - a^2 v) = U'' v: the coefficient of its highest derivative varies and is zero inside, and
its discrete values sample a continuum. The unstable mode of U = sin(y) is right and is alone."""
import numpy as np
import pytest

import conatus as cn

EXACT = 0.31869852794915315       # Im c on |y| < pi with a = 0.4: shooting, DOP853 at rtol 1e-12
CONTINUUM = 1e-2                  # samples of the continuum come with imaginary parts up to 4e-3


@pytest.mark.parametrize("N, error", [(64, 1e-6), (96, 1e-8), (128, 1e-8)])
def test_the_unstable_mode_is_right_and_alone(N, error):
    """With the product cut at N a false mode grew faster at every N (Im c = 0.40 to 0.43)."""
    m = cn.Model(cn.Box(y=cn.walls(-np.pi, np.pi)), alpha=0.4)
    m.scalar("v")
    m.given(U=lambda y: np.sin(y))
    m.eigenvalue("c", growth="imag")
    m.equations("(U - c)*(dy(dy(v)) - alpha**2*v) + U*v = 0")
    m.at("walls", "v = 0")
    c = m.eigenvalues(N).values
    c = c[c.imag > CONTINUUM]
    assert c.size == 1 and abs(c[0] - 1j * EXACT) < error, c
