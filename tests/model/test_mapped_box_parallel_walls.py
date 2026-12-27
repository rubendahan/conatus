"""A mapped channel between two surfaces of the same shape: a metric term that is zero up to rounding is judged
against its partner, not against itself."""
import numpy as np

import conatus as cn


def test_parallel_wavy_walls_are_accepted_and_the_flow_decays():
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi),
                              z=cn.between(bottom=lambda x: 0.05 * np.cos(x), top=lambda x: 2 + 0.05 * np.cos(x))))
    m.scalar("q")
    m.equations("dt(q) - lap(q) = 0")
    m.at("bottom", q=0)
    m.at("top", q=0)
    s = m.simulate((16, 24), scheme="RK222", dt=1e-3)
    s.initial(q=lambda x, z: np.sin(np.pi * (z - 0.05 * np.cos(x)) / 2))
    s.run(steps=200)
    # flat walls: exp(-pi^2 t / 4); the waves change the rate at the order of the squared slope
    np.testing.assert_allclose(np.abs(np.asarray(s.grid("q"))).max(), np.exp(-np.pi ** 2 * 0.2 / 4), rtol=0.02)
