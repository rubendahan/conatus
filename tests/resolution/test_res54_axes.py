"""Every axis has the run-time and the boundary-value resolution check: the infinite line,
the half line, compound walls and the mapped box. Up to 0.5.2 a run on them was never judged: a heat
equation 74 % off its closed form on the line gave no warning, and on the mapped box ``explain()`` said
nothing. The oracles are closed forms read on the solver's own grid."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus import resolution as R
from conatus.errors import InitialDataWarning, UnderResolvedWarning
from conatus.ir import tails as T
from conatus.ir.bases import Chebyshev, CompoundChebyshev, Hermite, Laguerre
from conatus.ir.coords import CartesianCoordinates
from conatus.reference.transforms import grid as T_grid
from conatus.resolution import SOLVE_TAIL_TOL
from conatus.timestep.integrator import RUN_TAIL_TOL, RUN_WALL_TAIL_TOL
from tests.resolution import res54_fields as F

P = 2 * np.pi
WALLS = {"walls": lambda: cn.Box(z=cn.walls(0, 1)), "compound": lambda: cn.Box(z=cn.walls(0, 0.5, 1)),
         "box2d": lambda: cn.Box(x=cn.periodic(P), z=cn.walls(0, 1)),
         "mapped": lambda: cn.MappedBox(x=cn.periodic(P), z=cn.between(bottom=lambda x: 0.05 * np.cos(x), top=1.0))}


def _size(geom, n):
    return {"compound": {"z": (n // 2, n // 2)}, "walls": n}.get(geom, (16, n))


def _run(sim, **ic):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if ic:
            sim.initial(**ic)
        sim.run(steps=40)
    return sum(issubclass(x.category, UnderResolvedWarning) for x in w)


def _layer(geom, eps, n):
    """dt(u) = eps lap(u) - 10 u + 10 from rest to its steady wall layers of width sqrt(eps / 10)."""
    m = cn.Model(WALLS[geom](), name="layer", eps=eps)
    m.scalar("u")
    m.equations("dt(u) - eps*lap(u) + 10*u = 10")
    m.at("bottom", u=0)
    m.at("top", u=0)
    return m.simulate(_size(geom, n), scheme="RK443", dt=0.025)


@pytest.mark.parametrize("geom", sorted(WALLS))
def test_a_wall_layer_is_warned_when_unresolved_and_only_then(geom):
    thin = _layer(geom, 1e-5, 24)
    assert _run(thin) >= 1, thin.explain()
    thick = _layer(geom, 1.0, 48)
    assert _run(thick) == 0
    assert "(none so far)" in thick.explain()


def _spread(axis, n, d):
    """The heat equation from a Gaussian of width d (times y on the half line, zero at its wall)."""
    half = axis == "half"
    m = cn.Model(cn.Box(y=cn.half_line(scale=0.5)) if half else cn.Box(y=cn.line(scale=1.0)), name="heat")
    m.scalar("u")
    m.equations("dt(u) - lap(u) = 0")
    if half:
        m.at("wall", "u = 0")
    sim = m.simulate(n, scheme="RK443", dt=2.5e-4)
    count = _run(sim, u=lambda y: (y if half else 1.0) * np.exp(-y * y / (2 * d * d)))
    y, s2 = np.real(np.asarray(sim.coordinate("y"))).ravel(), d * d + 2 * sim.t
    exact = (y if half else 1.0) * (d * d / s2) ** (1.5 if half else 0.5) * np.exp(-y * y / (2 * s2))
    err = np.abs(np.real(np.asarray(sim.grid("u"))).ravel() - exact).max() / np.abs(exact).max()
    return sim, count, err


@pytest.mark.parametrize("axis", ["line", "half"])
def test_a_narrow_gaussian_on_an_unbounded_axis_is_warned_and_a_resolved_one_is_not(axis):
    sim, count, err = _spread(axis, 24, 0.05)
    assert err > 1e-2 and count >= 1, (err, sim.explain())
    sim, count, err = _spread(axis, 96, 0.8)
    assert err < 1e-6 and count == 0, (err, sim.explain())
    assert "(none so far)" in sim.explain()


def test_boundary_value_solves_are_judged_on_the_same_axes():
    for geom in ("compound", "mapped"):
        for eps, n, bad in ((1e-6, 24, True), (1.0, 40, False)):
            m = cn.Model(WALLS[geom](), name="layer", eps=eps)
            m.scalar("u")
            m.equations("eps*lap(u) - u = -1")
            m.at("bottom", u=0)
            m.at("top", u=0)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                text = m.solve(_size(geom, n)).explain()
            assert any(issubclass(x.category, UnderResolvedWarning) for x in w) == bad, (geom, eps, text)
            assert ("UNDER-RESOLVED" in text) == bad and "no mode numbers" not in text


def test_too_few_modes_is_not_a_clean_bill():
    """On 8 Chebyshev modes a small tail shows nothing: explain() says "not judged", never "none so far"."""
    sim = _layer("box2d", 10.0, 8)
    _run(sim)
    text = sim.explain()
    assert "none so far" not in text and "not judged, too few modes" in text and "(N = 8)" in text


def test_envelopes_of_the_new_axes():
    y = CartesianCoordinates("y")["y"]
    c = 0.5 ** np.arange(20)
    for b in (Hermite(y, 20, dealias=1.5), Laguerre(y, 20, dealias=1.5)):
        (e,) = T.axis_envelopes(b, c)              # relative to the largest coefficient, mode 0 included
        assert np.isclose(T.envelope_tail(e.E), 0.5 ** (20 + 1 - T.tail_window(21) - 1))
        (g,) = T.axis_envelopes(b, np.eye(20)[0])  # a Gaussian (an exponential) of the declared scale
        assert T.envelope_tail(g.E) == 0.0
    b = CompoundChebyshev(y, (10, 10), (0, 0.5, 1), dealias=1.5)
    flat = np.concatenate([np.r_[1.0, np.full(9, 1e-15)], 0.5 ** np.arange(10)])
    one, two = T.axis_envelopes(b, flat)           # the rounding of a constant piece is no tail
    assert T.envelope_tail(one.E) < 1e-14 and np.isclose(T.envelope_tail(two.E), 0.5 ** 7)
    assert (one.where, two.where) == (" on [0, 0.5]", " on [0.5, 1]")
    (e,) = T.axis_envelopes(Chebyshev(y, 20, (0, 1), dealias=1.5), c)
    assert np.array_equal(e.E, T.mode_envelope(c, np.arange(20), 20))


def _projected(axis, n, f):
    """(judged bad by a run, judged bad by a solve, true error) of the projection of ``f`` on n functions."""
    k = np.arange(1, n)
    if axis == "line":
        t = np.linalg.eigvalsh(np.diag(np.sqrt(k / 2), 1) + np.diag(np.sqrt(k / 2), -1))
        fn, x, basis = F._hermite, np.linspace(-20, 20, 2001), Hermite
    else:
        t = np.linalg.eigvalsh(np.diag(2.0 * np.arange(n) + 1) + np.diag(1.0 * k, 1) + np.diag(1.0 * k, -1))
        fn, x, basis = F._laguerre, np.linspace(0, 40, 2001), Laguerre
    V = fn(n, t)
    c = V.T @ (f(t) / (V ** 2).sum(axis=1))
    (e,) = T.axis_envelopes(basis(CartesianCoordinates("y")["y"], n, dealias=1.5), np.abs(c))
    tail = T.envelope_tail(e.E)
    err = np.abs(fn(n, x) @ c - f(x)).max() / np.abs(f(x)).max()
    return tail > RUN_TAIL_TOL or T.wall_tail(e.E) > RUN_WALL_TAIL_TOL, tail > SOLVE_TAIL_TOL, err


@pytest.mark.parametrize("axis,n,f", [
    ("line", 128, lambda y: (1 + y * y) ** -2.0), ("line", 48, lambda y: np.exp(-np.sqrt(1 + y * y))),
    ("line", 64, lambda y: np.exp(-y * y / (2 * 0.4 ** 2))), ("line", 96, lambda y: np.exp(-y * y / (2 * 2.5 ** 2))),
    ("half", 96, lambda y: (1 + y) ** -2.0), ("half", 96, lambda y: np.exp(-y / 0.2)),
    ("half", 64, lambda y: np.exp(-y / 20))])
def test_a_slow_decay_or_an_unmatched_scale_that_is_right_is_not_warned(axis, n, f):
    run, solve, err = _projected(axis, n, f)
    assert err < 1e-4 and not run and not solve, (run, solve, err)


@pytest.mark.parametrize("axis,n,f", [
    ("line", 64, lambda y: (1 + y * y) ** -0.5), ("line", 96, lambda y: np.exp(-y * y / 0.02)),
    ("half", 32, lambda y: (1 + y) ** -0.5), ("half", 64, lambda y: np.exp(-y / 0.05))])
def test_a_slow_decay_or_an_unmatched_scale_that_is_wrong_is_warned(axis, n, f):
    run, solve, err = _projected(axis, n, f)
    assert err > 1e-2 and run and solve, (run, solve, err)


@pytest.mark.parametrize("bottom", [0.0, 1.0])
def test_a_compound_piece_where_the_solution_is_constant_to_rounding_is_not_warned(bottom):
    """u - bottom falls from the top wall over 0.02: on the lower piece it is a constant to 1e-11."""
    m = cn.Model(WALLS["compound"](), name="layer", eps=4e-4, b=bottom)
    m.scalar("u")
    m.equations("eps*lap(u) - u = -b")
    m.at("bottom", u=bottom)
    m.at("top", u=bottom + 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        sol = m.solve({"z": (24, 48)})
    z = np.real(np.asarray(sol.coordinate("z"))).ravel()
    exact = bottom + np.exp((z - 1) / 0.02)
    assert np.abs(np.real(np.asarray(sol.grid("u"))).ravel() - exact).max() < 1e-8
    r = cn.Model(WALLS["compound"](), name="rest", eps=4e-4, b=bottom)
    r.scalar("u")
    r.equations("dt(u) - eps*lap(u) + u = b")
    r.at("bottom", u=bottom)
    r.at("top", u=bottom)
    assert _run(r.simulate({"z": (24, 24)}, scheme="RK443", dt=0.05), u=lambda z: bottom + 0.0 * z) == 0


def test_a_spike_between_the_points_of_a_compound_axis_is_seen():
    """Its values on the grid are zero, so no tail shows it: the data are sampled off the grid, as on a box."""
    m = cn.Model(WALLS["compound"](), name="spike")
    m.scalar("u")
    m.given(f=lambda z: np.exp(-((z - 0.27) / 0.002) ** 2))
    m.equations("lap(u) - u = f")
    m.at("bottom", u=0)
    m.at("top", u=0)
    with pytest.warns(UnderResolvedWarning, match="misfit"):
        m.solve({"z": (12, 12)})


def test_unresolved_initial_data_on_the_line_are_warned():
    """The heat equation then smooths the state: no later tail shows the 6 % error it leaves."""
    m = cn.Model(cn.Box(y=cn.line(scale=1.0)), name="heat")
    m.scalar("u")
    m.equations("dt(u) - lap(u) = 0")
    sim = m.simulate(96, scheme="RK443", dt=5e-4)
    with pytest.warns(InitialDataWarning, match="along y: misfit"):
        sim.initial(u=lambda y: np.exp(-y * y / 0.02))
    with warnings.catch_warnings():
        warnings.simplefilter("error", InitialDataWarning)
        sim.initial(u=lambda y: np.exp(-y * y / 2))


@pytest.mark.parametrize("make", [
    lambda y: CompoundChebyshev(y, (12, 20), (0, 0.3, 2), dealias=1.5), lambda y: Hermite(y, 24, 0.5, 0.7, dealias=1.5),
    lambda y: Laguerre(y, 24, 0.5, 0.7, dealias=1.5)])
def test_the_probe_holds_exactly_what_the_basis_holds(make):
    """A function of the basis has no misfit off the grid; one it does not hold has its true one."""
    b = make(CartesianCoordinates("y")["y"])
    nodes = np.asarray(T_grid(b, dealias=False)).ravel()
    if isinstance(b, CompoundChebyshev):
        def held(x):
            return np.where(x < 0.3, x ** 3 - x, 0.3 ** 3 - 0.3 + (x - 0.3) ** 5)[:, None]
    else:
        def held(x):
            t = (x - 0.5) / 0.7
            return ((1 + t + t ** 3) * np.exp(-t * t / 2 if isinstance(b, Hermite) else -t / 2))[:, None]
    assert R._probe_direction(lambda x, line: held(x), b, nodes, {}).misfit < 1e-10
    out = R._probe_direction(lambda x, line: held(x) + np.exp(-((x[:, None] - 0.9) / 1e-2) ** 2), b, nodes, {})
    assert out.misfit > R.SOLVE_DATA_PROBE_TOL and not out.reason      # relative to the variation of held(x)


def test_the_mapped_stokes_problem_has_its_gauge_and_its_verdict():
    m = cn.Model(WALLS["mapped"](), name="stokes")
    m.velocity("u")
    m.pressure("p")
    m.given(f=lambda x, z: np.stack([np.sin(x) * z, 0.0 * z]), rank=1)
    m.equations("-lap(u) + grad(p) = f", "div(u) = 0")
    m.at("bottom", u=0)
    m.at("top", u=0)
    assert "largest spectral tail" in m.solve((16, 24)).explain()


def test_too_few_radial_functions_for_a_wall_layer_are_warned_and_a_parabola_is_not():
    """Hartmann layers of width 0.01 in a pipe on 6 radial functions: 45 % off; explain() alone said so."""
    def solve(eps, rhs):
        m = cn.Model(cn.Pipe(1.0, P), name="pipe", eps=eps)
        m.scalar("u")
        m.equations(rhs)
        m.at("wall", u=0)
        return m.solve((8, 6, 8))
    with pytest.warns(UnderResolvedWarning, match="cannot be judged.*last coefficient"):
        solve(0.01, "eps*eps*lap(u) - u = -1")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        solve(1.0, "eps*lap(u) = -1")


@pytest.mark.parametrize("level", [0.0, 0.3])
def test_an_unknown_that_is_zero_to_rounding_is_not_warned_on_a_short_direction(level):
    """dz(dz(u)) + tc(x) = cos(pi z) (1 + sin x) + level exp(sin x), u_z = 0 at the walls, no mean of u in z:
    tc = level exp(sin x) exactly. At level 0 the coefficients of tc are rounding, 1e-17 beside u of size 0.1,
    and their shape says nothing; at 0.3 the 8 points cut a real series."""
    from conatus.discretize import discretize
    from conatus.expert import LBVP, Domain, Field, RealFourier, diff, integ, interp, lift
    cs = CartesianCoordinates("x", "z")
    x, z = cs["x"], cs["z"]
    b = Chebyshev(z, 24, (0, 1), dealias=1)
    D = Domain(cs, [RealFourier(x, 8, (0, P), dealias=1), b])
    Q = D.without(z)
    u, f, t1, t2, tc = Field("u", D), Field("f", D), Field("t1", Q), Field("t2", Q), Field("tc", Q)
    pb = LBVP([u, t1, t2, tc])
    pb.add_equation((diff(diff(u, z), z) + lift(t1, b, -1) + lift(t2, b, -2) + tc, f))
    for wall in ("left", "right"):
        pb.add_equation((interp(diff(u, z), z, wall), 0))
    pb.add_equation((integ(u, z), 0))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = discretize(pb).solve({f: lambda X, Z: np.cos(np.pi * Z) * (1 + np.sin(X))
                                    + level * np.exp(np.sin(X))})
    said = [str(x.message) for x in w if "cannot be judged" in str(x.message) and "tc along x" in str(x.message)]
    assert bool(said) == (level > 0), said
    if not level:
        assert np.abs(sol.grid("tc")).max() < 1e-12


def test_the_advice_names_the_scale_on_the_line_only():
    def on_the_line(y):
        return np.exp(-y ** 2 / 0.005)

    def on_the_circle(y):
        return np.exp(-np.sin(y / 2) ** 2 / 0.005)
    for geo, f, scale in ((cn.Box(y=cn.line(scale=1.0)), on_the_line, True),
                          (cn.Box(y=cn.periodic(P)), on_the_circle, False)):
        m = cn.Model(geo, name="narrow")
        m.scalar("u")
        m.given(f=f)
        m.equations("lap(u) - u = f")
        with pytest.warns(UnderResolvedWarning) as w:
            m.solve(24)
        text = " ".join(str(x.message) for x in w)
        assert ("another scale= of the basis" in text) == scale and "the error may be of that order" in text


def test_the_potential_of_an_oscillator_is_not_called_unresolved():
    """x**2 has no expansion in Hermite functions at any N, and the eigenvalues -(2k + 1) are right."""
    b = Hermite(CartesianCoordinates("y")["y"], 48, dealias=1.5)
    nodes = np.asarray(T_grid(b, dealias=False)).ravel()

    def probe(f):
        return R._probe_direction(lambda x, line: f(x)[:, None], b, nodes, {}, decaying=True)
    assert "does not decay" in probe(lambda x: x ** 2).reason
    assert "does not decay" in probe(lambda x: 1 + np.exp(-x ** 2)).reason
    assert probe(lambda x: np.exp(-(x / 0.02) ** 2)).misfit > R.SOLVE_DATA_PROBE_TOL
    m = cn.Model(cn.Box(y=cn.line(scale=1.0)), name="oscillator")
    m.scalar("u")
    m.given(V=lambda y: y ** 2)
    m.eigenvalue("s", growth="real")
    m.equations("s*u = lap(u) - V*u")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        s = np.sort(np.real(m.eigenvalues(48).values))[::-1]
    assert np.allclose(s[:4], [-1, -3, -5, -7], atol=1e-8)


def _short(geom, n, rhs, **given):
    m = cn.Model(WALLS[geom](), name="short")
    m.scalar("u")
    m.given(**given)
    m.equations(rhs)
    m.at("bottom", u=0)
    m.at("top", u=0)
    return m.solve(_size(geom, n))


@pytest.mark.parametrize("geom", ["walls", "mapped"])
@pytest.mark.parametrize("n,rhs,f", [
    (6, "0.0004*lap(u) - u = -1", None),                                         # Hartmann layers of width 0.02
    (5, "lap(u) = f", lambda z: 80 * (2 * z - 1) ** 3)])                           # t^5 - t, t = 2 z - 1
def test_a_symmetric_solution_on_few_modes_is_warned(geom, n, rhs, f):
    """Its last coefficient is zero by parity on these N: the larger of the last two is read."""
    with pytest.warns(UnderResolvedWarning, match="last coefficient"):
        _short(geom, n, rhs, **({} if f is None else {"f": f}))


@pytest.mark.parametrize("geom", ["walls", "mapped"])
def test_a_layer_driven_by_a_constant_unknown_on_few_modes_is_warned(geom):
    m = cn.Model(WALLS[geom](), name="driven")
    m.scalar("u")
    m.scalar("w")
    m.equations("0.0004*lap(u) - u + w = 0", "lap(w) = 0")
    m.at("bottom", u=0, w=1)
    m.at("top", u=0, w=1)
    with pytest.warns(UnderResolvedWarning, match="u along z.*last coefficient"):
        m.solve(_size(geom, 6))


def _wave(k, n, run=False):
    m = cn.Model(WALLS["mapped"](), name="wave")
    m.scalar("u")
    if not run:
        m.given(f=lambda x, z: np.cos(k * x) * np.sin(np.pi * z))
    m.equations("dt(u) - lap(u) = 0" if run else "lap(u) = f")
    m.at("bottom", u=0)
    m.at("top", u=0)
    if not run:
        return m.solve(n)
    s = m.simulate(n, scheme="RK443", dt=1e-4)
    s.initial(u=lambda x, z: np.cos(k * x) * np.sin(np.pi * z))
    return s


def test_data_folded_by_the_grid_of_a_mapped_box_are_warned():
    """cos(23 x) on 24 points is cos(x) at every point: the solution was 50 times too large, in silence."""
    with pytest.warns(UnderResolvedWarning, match="given f along x"):
        sol = _wave(23, (24, 24))
    assert "INPUT DATA NOT RESOLVED" in sol.explain()
    with pytest.warns(InitialDataWarning, match="u along x"):
        s = _wave(23, (24, 24), run=True)
    assert "u along x: misfit" in s.explain()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        warnings.simplefilter("error", InitialDataWarning)
        sol, s = _wave(3, (32, 24)), _wave(3, (32, 24), run=True)
    assert "given f along x: a feature narrower" in sol.explain() and "off the two lines sampled" in sol.explain()
    assert "initial data of u along x: a feature narrower" in s.explain()


def test_a_direction_too_short_to_judge_is_not_followed_by_none_so_far():
    sim = _layer("walls", 10.0, 6)
    _run(sim)
    assert "none so far" not in sim.explain() and "not judged (fewer than" in sim.explain()


def test_the_scale_is_advised_only_for_the_axis_that_is_flagged():
    from conatus.discretize.plan import more_modes
    m = cn.Model(cn.Box(x=cn.periodic(P), y=cn.line(scale=1.0)), name="both")
    m.scalar("u")
    m.equations("lap(u) - u = 1")
    plan = m.compile((8, 12)).discretize()
    assert "another scale=" in more_modes(plan, "r", ["u along y: tail 1"])
    assert "another scale=" not in more_modes(plan, "r", ["u along x: tail 1"])


def _surface():
    """u = (z - b)(t - z) cos 2x, zero on both surfaces, its wall values as the trace of u: about 1e-17."""
    import sympy as sp
    X, Z = sp.symbols("x z")
    b = sp.cos(X) / 10 + sp.sin(2 * X) / 20 + sp.cos(3 * X + 1) / 30
    t = 1 + sp.sin(X) / 10
    us = (Z - b) * (t - Z) * sp.cos(2 * X)
    return [sp.lambdify(a, e, "numpy") for a, e in (
        ((X, Z), us), ((X, Z), sp.diff(us, X, 2) + sp.diff(us, Z, 2)), (X, b), (X, t))]


def _zero_on_the_surface(run, n=(48, 32), wall=lambda x: 0.0):
    U, lap, b, t = _surface()
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: b(x), top=lambda x: t(x))),
                 name="surface")
    m.scalar("u")
    m.given(f=lambda x, z: -lap(x, z))
    m.equations("dt(u) - lap(u) = f" if run else "-lap(u) = f")
    m.at("bottom", u=lambda x: U(x, b(x)) + wall(x))
    m.at("top", u=lambda x: U(x, t(x)))
    return U, (m.simulate(n, scheme="RK222", dt=1e-3) if run else m.solve(n))


def _noise(x):
    """The rounding of terms that cancel, of size about 1e-3: not negligible beside a solution of size 0.2."""
    return 1e13 * (((1 + np.cos(x)) - 1) - np.cos(x) * 1.0)


def test_wall_data_that_are_zero_to_rounding_are_not_called_unresolved():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        warnings.simplefilter("error", InitialDataWarning)
        U, sol = _zero_on_the_surface(False)
        _, sim = _zero_on_the_surface(True)
        assert "judged with the first state" in sim.explain()
        sim.initial(u=lambda x, z: U(x, z))
        sim.run(steps=2)
    x, z = sol.coordinate("x"), sol.coordinate("z")
    assert np.abs(sol.grid("u") - U(x, z)).max() < 1e-12
    for text in (sol.explain(), sim.explain()):
        assert "along x: zero to rounding" in text and "INPUT DATA NOT RESOLVED" not in text


@pytest.mark.parametrize("wall", [_noise, lambda x: 1e-3 * np.cos(47 * x), lambda x: 1e-3 * np.sign(x - np.pi)])
def test_wall_data_that_move_the_solution_are_still_warned(wall):
    with pytest.warns(UnderResolvedWarning, match="bottom.* along x"):
        _zero_on_the_surface(False, wall=wall)
    with pytest.warns(UnderResolvedWarning, match="bottom.* along x"):
        U, sim = _zero_on_the_surface(True, wall=wall)
        sim.initial(u=lambda x, z: U(x, z))


def test_rounding_in_the_data_of_a_run_from_zero_is_said_at_the_first_step():
    _, sim = _zero_on_the_surface(True)
    with pytest.warns(UnderResolvedWarning, match="input data"):
        sim.run(steps=1)


@pytest.mark.parametrize("scale, warned", [(1.0, False), (1e13, True)])
def test_initial_data_that_are_zero_to_rounding_beside_the_others(scale, warned):
    m = cn.Model(WALLS["mapped"](), name="two")
    m.scalar("u")
    m.scalar("w")
    m.equations("dt(u) - lap(u) = 0", "dt(w) - lap(w) = u")
    for side in ("bottom", "top"):
        m.at(side, u=0, w=0)
    sim = m.simulate((32, 24), scheme="RK222", dt=1e-3)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        sim.initial(u=lambda x, z: np.cos(x) * np.sin(np.pi * z),
                    w=lambda x, z: scale * (((1 + np.cos(x)) - 1) - np.cos(x) + 0 * z))
    assert any(issubclass(s.category, InitialDataWarning) for s in seen) == warned
    assert ("initial data of w along x: zero to rounding" in sim.explain()) != warned


def test_integer_data_on_a_mapped_box():
    m = cn.Model(WALLS["mapped"](), name="whole")
    m.scalar("u")
    m.given(f=lambda x, z: np.ones(np.shape(z), dtype=int))
    m.equations("lap(u) = f")
    m.at("bottom", u=0)
    m.at("top", u=0)
    n = m.solve((24, 16)).grid("u")
    m = cn.Model(WALLS["mapped"](), name="real")
    m.scalar("u")
    m.equations("lap(u) = 1")
    m.at("bottom", u=0)
    m.at("top", u=0)
    assert np.abs(n - m.solve((24, 16)).grid("u")).max() < 1e-13


def test_a_generator_in_data_of_one_coordinate_is_not_advanced():
    """The function of z alone is wrapped for the box in (x, z), and the wrapper hid the generator."""
    rng, calls = np.random.default_rng(3), []

    def f(z):
        calls.append(np.size(z))
        return 1 + 0 * z * rng.random(np.shape(z))
    m = cn.Model(cn.Box(x=cn.periodic(P), z=cn.walls(0, 1)), name="draws")
    m.scalar("u")
    m.given(f=lambda z: f(z) + 0 * rng.random())
    m.equations("lap(u) = f")
    m.at("bottom", u=0)
    m.at("top", u=0)
    sol = m.solve((8, 16))
    assert "holds a random generator" in sol.explain()
    assert max(calls) < 1000                       # never on the dense points of the check
