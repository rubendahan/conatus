"""Initial data the basis cannot hold are warned on curved geometries, and so is a feature narrower
than the grid spacing on a box.

Oracle: the state the run starts from, on its grid, against the analytic data (NumPy): a blob on a
disk of radius 2 at N = (32, 16) starts 3 % off. Before, neither was checked.
"""
import itertools
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import InitialDataWarning, InputTypeError


def _start(geo, N, f, wall="wall"):
    m = cn.Model(geo, name="start", k=0.1)
    m.scalar("u")
    m.equations("dt(u) = k*lap(u)")
    if wall:
        m.at(wall, u=0)
    s = m.simulate(N=N, scheme="SBDF1", dt=1e-9)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.initial(u=f)
    return s, [str(x.message) for x in w if issubclass(x.category, InitialDataWarning)]


def _off(s, f):
    phi, r = (np.asarray(s.coordinate(c)).ravel() for c in ("phi", "r"))
    v = f(phi[:, None], r[None, :])
    return np.abs(s.grid("u") - v).max() / np.ptp(v)


def _blob(phi, r):
    return (1 - (r / 2) ** 2) * np.exp(-((r * np.cos(phi) - 0.3) ** 2 + (r * np.sin(phi)) ** 2) / 0.05)


@pytest.mark.parametrize("offset", [0.0, 1e6])
def test_a_blob_the_disk_basis_cannot_hold_is_warned(offset):
    f = lambda phi, r: offset + _blob(phi, r)                                   # noqa: E731
    s, msgs = _start(cn.Disk(2.0), (32, 16), f)
    assert _off(s, f) > 1e-3
    assert len(msgs) == 1 and "misfit" in msgs[0], msgs
    assert "misfit" in s.explain()


@pytest.mark.parametrize("scale, offset", [(1.0, 0.0), (1e-12, 0.0), (1e12, 0.0), (1.0, 1e6), (1.0, 1e12), (0.0, 0.0),
                                           (0.0, 3.0)])
def test_resolved_data_on_a_disk_are_silent(scale, offset):
    def f(phi, r):
        return offset + scale * (1 - (r / 2) ** 2) * (1 + r * np.cos(phi) / 2)
    s, msgs = _start(cn.Disk(2.0), (32, 16), f)
    assert not msgs, msgs
    assert np.abs(s.grid("u") - f(s.coordinate("phi").reshape(-1, 1), s.coordinate("r").reshape(1, -1))).max() \
        <= 1e-9 * scale + 1e-12 * offset


@pytest.mark.parametrize("geo, N, wall", [(cn.Ball(1.0), (16, 12, 16), "wall"),
                                          (cn.Shell(1.0, 2.0), (16, 12, 16), "walls")])
def test_ball_and_shell(geo, N, wall):
    def good(phi, theta, r):
        return r * np.sin(theta) * np.cos(phi) + r ** 2

    def narrow(phi, theta, r):
        x, y, z = r * np.sin(theta) * np.cos(phi), r * np.sin(theta) * np.sin(phi), r * np.cos(theta)
        return np.exp(-((x - 0.3) ** 2 + y ** 2 + (z - 1.0) ** 2) / 0.03)
    assert not _start(geo, N, good, wall)[1]
    assert any("misfit" in m for m in _start(geo, N, narrow, wall)[1])


def test_non_finite_data_on_a_disk_are_refused():
    with pytest.raises(InputTypeError, match="non-finite"):
        _start(cn.Disk(1.0), (16, 8), lambda phi, r: np.where(r > 0.5, np.nan, 1.0) + 0 * phi)


@pytest.mark.parametrize("w, warned", [(0.3, False), (1e-3, True), (1e-4, True)])
def test_a_feature_between_the_points_of_a_box(w, warned):
    def f(z):
        return (1 - z ** 2) * (1 + np.exp(-((z - 0.3052) / w) ** 2))
    s, msgs = _start(cn.Box(z=cn.walls(-1, 1)), 96, f, "walls")
    assert bool(msgs) == warned, msgs


# ---------------------------------------------------------------- the check does not change the run
GEOMETRIES = {"box": (lambda: cn.Box(z=cn.walls(-1, 1)), 16, "walls", ("z",)),
              "disk": (lambda: cn.Disk(1.0), (16, 8), "wall", ("phi", "r")),
              "shell": (lambda: cn.Shell(0.5, 1.0), (8, 6, 12), "walls", ("phi", "theta", "r"))}


def _simulation(kind):
    geo, N, wall, _ = GEOMETRIES[kind]
    m = cn.Model(geo(), name="seeded", k=0.1)
    m.scalar("u")
    m.equations("dt(u) = k*lap(u)")
    m.at(wall, u=0)
    return m.simulate(N=N, scheme="SBDF1", dt=1e-6)


class _Noise:
    """An object with a call, that holds its generator as an attribute."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def draw(self, *x):
        return self.rng.standard_normal(np.broadcast(*x).shape)


def _random_source(how):
    """draw(*grids) with a fresh seeded generator, held in the way ``how``."""
    if how == "closure":
        rng = np.random.default_rng(0)
        return lambda *x: rng.standard_normal(np.broadcast(*x).shape)
    if how == "helper":
        rng = np.random.default_rng(0)

        def helper(shape):
            return rng.standard_normal(shape)
        return lambda *x: helper(np.broadcast(*x).shape)
    if how == "method":
        return _Noise(0).draw
    old = np.random.RandomState(0)
    return lambda *x: old.standard_normal(np.broadcast(*x).shape)


def _callable(kind, draw):
    return {("z",): lambda z: draw(z), ("phi", "r"): lambda phi, r: draw(phi, r),
            ("phi", "theta", "r"): lambda phi, theta, r: draw(phi, theta, r)}[GEOMETRIES[kind][3]]


@pytest.mark.parametrize("how", ["closure", "helper", "method", "legacy"])
@pytest.mark.parametrize("kind", list(GEOMETRIES))
def test_a_seeded_start_is_the_same_with_and_without_the_check(kind, how):
    """The global NumPy generator is tested in a process of its own: acceptance script F1174."""
    states, after = [], []
    for check in (True, False):
        draw = _random_source(how)
        s = _simulation(kind)
        s.initial(u=_callable(kind, draw), check=check)
        states.append(s.grid("u"))
        after.append(draw(np.zeros(3)))                  # the next draw of the user
    assert np.array_equal(*states) and np.array_equal(*after)
    assert np.abs(states[0]).max() > 0


@pytest.mark.parametrize("kind", list(GEOMETRIES))
def test_a_callable_undefined_off_the_grid_is_named_not_refused(kind):
    s = _simulation(kind)
    seen = []

    def table(*x):
        shape = np.broadcast(*x).shape
        seen.append(shape)
        if shape != seen[0]:
            raise IndexError("no value there")
        return np.ones(shape)
    s.initial(u=_callable(kind, table))
    text = s.explain()
    assert "IndexError" in text and "initial data of u" in text, text


class _Slots:
    """A generator the search for generators does not see."""
    __slots__ = ("_g",)

    def __init__(self):
        self._g = np.random.default_rng(0)

    def __call__(self, *x):
        return self._g.standard_normal(np.broadcast(*x).shape)


def _counter():
    n = itertools.count(1)
    return lambda *x: next(n) + np.zeros(np.broadcast(*x).shape)


def _spawner():
    seeds = np.random.SeedSequence(0)
    return lambda *x: np.random.default_rng(seeds.spawn(1)[0]).standard_normal(np.broadcast(*x).shape)


@pytest.mark.parametrize("hidden", [_counter, _Slots, _spawner])
@pytest.mark.parametrize("kind", list(GEOMETRIES))
def test_hidden_state_starts_from_the_first_values(kind, hidden):
    states = []
    for check in (True, False):
        s = _simulation(kind)
        s.initial(u=_callable(kind, hidden()), check=check)
        states.append(s.grid("u"))
        assert ("depend on how often it was called" in s.explain()) == check
    assert np.array_equal(*states) and np.abs(states[0]).max() > 0


@pytest.mark.parametrize("check", [True, False])
def test_an_unseeded_start_is_the_first_draw_and_a_second_start_a_new_one(check):
    rng, drawn = np.random.default_rng(), []

    def noise(z):
        drawn.append(rng.standard_normal(np.shape(z)))
        return drawn[-1]
    s = _simulation("box")
    s.initial(u=noise, check=check)
    assert np.abs(s.grid("u").ravel() - drawn[0].ravel()).max() < 1e-12
    n = len(drawn)
    s.initial(u=noise, check=check)
    assert np.abs(s.grid("u").ravel() - drawn[n].ravel()).max() < 1e-12
    assert np.abs(drawn[n] - drawn[0]).max() > 1e-3


@pytest.mark.parametrize("order", [("u", "w"), ("w", "u")])
def test_two_unknowns_and_a_function_of_the_equations_share_a_generator(order):
    """One seeded generator gives both starts and a random m.function: same start and same three steps
    with and without the check, the unknowns drawing in the order of the model."""
    runs = []
    for check in (True, False):
        rng = np.random.default_rng(0)
        m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="shared", k=0.1)
        m.scalar("u")
        m.scalar("w")
        m.function("g", lambda u, rng=rng: rng.standard_normal(np.shape(u)))
        m.equations("dt(u) = k*lap(u) + g(w)", "dt(w) = k*lap(w)")
        m.at("walls", u=0, w=0)
        s = m.simulate(N=16, scheme="SBDF1", dt=1e-3)
        first = np.random.default_rng()
        first.bit_generator.state = rng.bit_generator.state     # what the construction drew is behind
        s.initial(**{k: (lambda z: rng.standard_normal(np.shape(z))) for k in order}, check=check)
        for name in ("u", "w"):
            assert np.abs(s.grid(name).ravel() - first.standard_normal(16)).max() < 1e-12, (name, check)
        s.run(steps=3)
        runs.append(np.concatenate([s.grid("u").ravel(), s.grid("w").ravel()]))
    assert np.array_equal(*runs)


def test_a_misfit_under_the_rounding_of_an_offset_is_said_not_judged():
    s, msgs = _start(cn.Disk(1.0), (32, 16), lambda phi, r: 1e12 + np.exp(
        -((r * np.cos(phi) - 0.3) ** 2 + (r * np.sin(phi)) ** 2) / 0.02))
    assert not msgs
    assert "not judged, the misfit" in s.explain()
