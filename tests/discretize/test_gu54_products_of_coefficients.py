"""Two or more coefficients that vary between the walls, multiplied on one term.

Oracle: the coefficients are chosen so that their product is known (exp(-D z) exp(D z) = 1), and the rows must be
those of the same equation written with the product. Each multiplication used to be cut at N rows: what the first
one lost came back multiplied by the second one, up to exp(D)."""
import re
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.discretize import conditioning
from conatus.discretize.rounding import Perturbation
from conatus.errors import CorrectnessWarning, RankError

D = 16.0
GIVEN = {"a": lambda z: np.exp(-D * z), "b": lambda z: np.exp(D * z), "c": lambda z: 1 + z}


def model(text, given=GIVEN, geometry=None, **params):
    m = cn.Model(geometry or cn.Box(z=cn.walls(0, 1)), name="products", D=D, **params)
    m.scalar("u")
    m.given(**{k: v for k, v in given.items() if k in text.replace("grad", "").replace("lap", "")})
    m.equations(text)
    m.at("walls", u=0)
    return m


def rows(text, n, **kw):
    plan = model(text, **kw).simulate(n, scheme="RK222", dt=1.0).plan
    gm = plan.matrices()
    bulk = [i for i, r in enumerate(gm.rows) if plan.eq_kind[r[0]] == "bulk"]
    return np.hstack([gm.L.toarray()[bulk], gm.M.toarray()[bulk]])


SAME = {
    "a*b*u": "u", "b*a*u": "u", "a*b*c*u": "c*u", "a*c*b*dz(u)": "c*dz(u)", "a*(b*u + b*dz(u))": "u + dz(u)", "a*dz(b*u)": "dz(u) + D*u",
    "dz(a)/a*u": "-D*u", "dz(a)/a*dz(u)": "-D*dz(u)", "dz(a)*b*dz(u)": "-D*dz(u)",
}


@pytest.mark.parametrize("walls, n", [((0, 1), 32), ((0, 1), 48), ((0, 0.4, 1), (32, 32))],
                         ids=["32", "48", "two pieces"])
@pytest.mark.parametrize("text", SAME)
def test_the_rows_are_those_of_the_product(text, walls, n):
    box = cn.Box(z=cn.walls(*walls))
    got, want = (rows(f"dt(u) - lap(u) + {x} = 0", n, geometry=box) for x in (text, SAME[text]))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * np.abs(want).max())


@pytest.mark.parametrize("text", ["b*dz(a*dz(u))", "div(a*grad(u))/a", "lap(u) + dz(a)/a*dz(u)"])
def test_the_forms_of_a_stratified_diffusion_agree(text):
    got, want = (rows(f"dt(u) - ({x}) = 0", 32) for x in (text, "lap(u) - D*dz(u)"))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * np.abs(want).max())


def test_one_coefficient_keeps_its_rows():
    plan = model("dt(u) - lap(u) + a*u + c*dz(u) = 0").simulate(32, scheme="RK222", dt=1.0).plan
    assert not any(plan._extra_rows) and "written whole" not in plan.explain()
    plan = model("dt(u) - lap(u) + a*c*u = 0").simulate(32, scheme="RK222", dt=1.0).plan
    assert plan._extra_rows.count(0) == len(plan._extra_rows) - 1 and "written whole" in plan.explain()


@pytest.mark.parametrize("dt", [1e-3, 1e-5])
@pytest.mark.parametrize("n", [32, 64])
def test_a_run_does_not_blow_up(n, dt):
    """exp(-20 z): 1e68 after 200 steps of 1e-5 at N = 64."""
    out = []
    for text in ("dz(rho)/rho*u", "c*u"):
        m = model(f"dt(u) - lap(u) + {text} = f", {"rho": lambda z: np.exp(-20 * z), "c": lambda z: -20 + 0 * z,
                                                  "f": lambda z: np.cos(3 * z) + 1})
        sim = m.simulate(n, scheme="SBDF2", dt=dt)
        sim.initial(u=0)
        sim.run(steps=200)
        out.append(sim.grid("u"))
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-7 * np.abs(out[1]).max())


def test_a_linearization_multiplies_the_base_by_the_coefficient():
    """a u^3 about U with a U^2 = 1: three coefficients on v, whose product is 3."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="cubic")
    m.scalar("u")
    m.given(a=lambda z: np.exp(-D * z), f=lambda z: (1 - D * D / 4) * np.exp(D * z / 2))
    m.equations("dt(u) - lap(u) = -a*u*u*u + f")
    m.at("bottom", u=1.0)
    m.at("top", u=float(np.exp(D / 2)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.linearize(about={"u": lambda z: np.exp(D * z / 2)}).eigenvalues(48)
    top = np.sort(np.real(np.asarray(getattr(r, "values", r))))[::-1][:3]
    np.testing.assert_allclose(top, [-3 - (k * np.pi) ** 2 for k in (1, 2, 3)], rtol=1e-6)


# Curved domains: s is the exponent, a = exp(-s), b = exp(s). The other side has one coefficient, or a sum
# times k*k = 1, whose terms are cut together, where those of the first side are.
CURVED = {
    "annulus": (lambda: cn.Annulus(1.0, 2.0), (4, 32), "walls", lambda r: 8 * r - 8),
    "shell": (lambda: cn.Shell(1.0, 2.0), (4, 4, 32), "walls", lambda r: 8 * r - 8),
    "disk": (lambda: cn.Disk(1.0), (4, 32), "wall", lambda r: 8 * r * r),
    "pipe": (lambda: cn.Pipe(1.0, 2.0), (4, 32, 4), "wall", lambda r: 8 * r * r),
    "ball": (lambda: cn.Ball(1.0), (4, 4, 32), "wall", lambda r: 8 * r * r),
}
FLUX = "lap(u) - dot(grad(s), grad(u))"
SAME_CURVED = [
    (g, x, y) for g in CURVED for x, y in (
        ("a*b*u", "u"), ("a*b*s*u", "s*u"),
        ("a*lap(b*u)", "k*k*(lap(u) + 2*dot(grad(s), grad(u)) + lap(s)*u + dot(grad(s), grad(s))*u)"),
        ("div(a*grad(u))/a", f"k*k*({FLUX})"), ("lap(u) + dot(grad(a), grad(u))/a", FLUX))
    if not (g == "shell" and x.startswith("div")) and not (g == "ball" and "dot" in x + y)]


def curved(geometry, text):
    build, size, at, s = CURVED[geometry]
    m = cn.Model(build(), name="products")
    m.scalar("u")
    known = {"a": lambda r: np.exp(-s(r)), "b": lambda r: np.exp(s(r)), "s": s, "k": lambda r: 1 + 0 * r}
    m.given(**{k: f for k, f in known.items() if k in text.translate(str.maketrans("()*/,+-", " " * 7)).split()})
    m.equations(f"dt(u) - lap(u) - ({text}) = 0")
    m.at(at, u=0)
    return m.simulate(size, scheme="RK222", dt=1.0).plan


@pytest.mark.parametrize("geometry, text, same", SAME_CURVED)
def test_the_rows_are_those_of_the_product_on_a_curved_domain(geometry, text, same):
    plan, ref = curved(geometry, text), curved(geometry, same)
    assert "written whole" in plan.explain()
    for g, h in list(zip(plan.groups, ref.groups, strict=True))[:4]:
        A, B = plan.matrices(g, False), ref.matrices(h, False)
        u = [j for j, col in enumerate(A.cols) if col[2] != "tau"]           # the taus follow the written form
        for x, y in ((A.L, B.L), (A.M, B.M)):
            np.testing.assert_allclose(x.toarray()[:, u], y.toarray()[:, u], rtol=0, atol=1e-6 * abs(y).max())


@pytest.mark.parametrize("geometry", CURVED)
def test_one_coefficient_keeps_its_rows_on_a_curved_domain(geometry):
    plan = curved(geometry, "a*u")
    assert not any(plan._extra_rows) and "written whole" not in plan.explain()


def mapped(text, height=0.0, s=11.5):
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: height * np.cos(x), top=1.0)), name="hill")
    m.scalar("u")
    known = {"a": lambda x, z: np.exp(-s * z), "b": lambda x, z: np.exp(s * z), "g": lambda x, z: s + 0 * z}
    m.given(**{k: f for k, f in known.items() if k in text.translate(str.maketrans("()*/,+-", " " * 7)).split()})
    m.equations(f"dt(u) - lap(u) - ({text}) = 0")
    m.at("walls", u=0)
    return m.simulate((16 if height else 6, 24), scheme="SBDF2", dt=1e-4)


@pytest.mark.parametrize("text, same", [("a*dz(b*u)", "dz(u) + g*u"), ("a*(b*u + b*dz(u))", "u + dz(u)"), ("a*dx(b*u)", "dx(u)")])
def test_the_rows_are_those_of_the_product_on_a_mapped_box(text, same):
    (A, B) = (mapped(x).plan for x in (text, same))
    assert "written whole" in A.explain() and "written whole" not in B.explain()
    A, B = A.matrices(), B.matrices()
    for x, y in ((A.L, B.L), (A.M, B.M)):
        np.testing.assert_allclose(x.toarray(), y.toarray(), rtol=0, atol=1e-6 * abs(y).max())


@pytest.mark.parametrize("height", [0.0, 0.02])
def test_a_run_on_a_mapped_box_does_not_blow_up(height):
    """1e170 for 0.6 after 500 steps, while every product was cut at N rows."""
    out = []
    for text in ("a*dz(b*u)", "dz(u) + g*u"):
        sim = mapped(text, height)
        sim.initial(u=lambda x, z: np.sin(np.pi * (z - height * np.cos(x)) / (1 - height * np.cos(x))))
        sim.run(steps=500)
        out.append(sim.grid("u"))
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-6 * np.abs(out[1]).max())


def stratified(D, sign=-1, time=False):
    """lap(u) - dz(rho)/rho u, rho = exp(sign D z): the coefficient is the number sign D."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="said")
    m.scalar("u")
    m.given(rho=lambda z: np.exp(sign * D * z))
    if not time:
        m.given(f=lambda z: -(9 + sign * D) * np.sin(3 * z))
        m.equations("lap(u) - dz(rho)/rho*u = f")
        m.at("z=0", u=0)
        m.at("z=1", u=float(np.sin(3.0)))
        return m
    m.equations("dt(u) - lap(u) + dz(rho)/rho*u = 0")
    m.at("walls", u=0)
    return m


@pytest.mark.parametrize("D, N", [(36, 40), (40, 64), (38, 32)])
def test_the_rates_of_a_coefficient_that_is_not_known_are_refused(D, N):
    """1e-2, 0.7 and 1e6 off in relative size: nothing was said of the first two."""
    with pytest.raises(RankError, match="the rounding of a coefficient.* moves the eigenvalue"):
        stratified(D, time=True).linearize(about={"u": lambda z: 0 * z}).eigenvalues(N)


@pytest.mark.parametrize("D, N", [(26, 64), (28, 48), (30, 64)])
def test_the_error_of_the_rates_is_said(D, N):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = stratified(D, time=True).linearize(about={"u": lambda z: 0 * z}).eigenvalues(N)
    text = next(str(x.message) for x in w if "moves the eigenvalue" in str(x.message))
    exact = -(np.pi * np.arange(1, 4)) ** 2 + D
    off = np.max(np.abs(np.sort(s.values.real)[::-1][:3] - exact))
    assert off <= float(re.search(r"by about (\S+),", text)[1]), (off, text)


@pytest.mark.parametrize("D, N", [(34, 32), (36, 32), (40, 64)])
def test_a_run_that_would_blow_up_is_refused(D, N):
    """2e113, 7e172 and 1e31 after 200 steps, with a warning that said 4e-2 for the first."""
    plan = stratified(D, time=True)
    for _ in range(2):                      # at every call, not once
        with pytest.raises(RankError, match="the rounding of a coefficient.* moves u"):
            plan.simulate(N, scheme="SBDF2", dt=1e-2)


def test_an_ordinary_density_ratio_is_silent_on_the_three_paths():
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        for D in (1, 3, 5):
            for N in (24, 32, 64):
                stratified(D).solve(N)
                stratified(D, time=True).simulate(N, scheme="SBDF2", dt=1e-3)
                stratified(D, time=True).linearize(about={"u": lambda z: 0 * z}).eigenvalues(N)


@pytest.mark.parametrize("basis", ["Legendre", "Ultraspherical", "Jacobi", "Chebyshev"])
@pytest.mark.parametrize("ratio", [40, 148])
def test_an_axis_that_cuts_each_product_says_so(basis, ratio):
    """u'' written rho (w u')', w = 1/rho: rates right at a ratio of 55 (40 is silent on every grid), 2e3 for -16 at 148 on the axes that keep N rows."""
    import conatus.expert as X
    from conatus.discretize import discretize
    s = np.log(ratio) - 1e-3
    cs = X.CartesianCoordinates("z")
    z = cs["z"]
    kind = {"Ultraspherical": {"lam": 1}, "Jacobi": {"a": 0.5, "b": -0.25}}.get(basis, {})
    axis = getattr(X, basis)(z, 24, (0, 1), dealias=1, **kind)
    dom = X.Domain(cs, [axis])
    u, r, w = (X.Field(n, dom) for n in ("u", "r", "w"))
    taus = [X.Field(f"t{i}", dom.without(z)) for i in (1, 2)]
    lam = {} if basis == "Chebyshev" else {"lam": 2}
    pb = X.IVP([u, *taus])
    pb.add_equation((X.dt(u) - r * X.diff(w * X.diff(u, z), z) + X.lift(taus[0], axis, -1, **lam)
                     + X.lift(taus[1], axis, -2, **lam), 0))
    pb.add_equation((X.interp(u, z, 0), 0))
    pb.add_equation((X.interp(u, z, 1), 0))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        discretize(pb, ncc={r: lambda z: np.exp(-s * z), w: lambda z: np.exp(s * z)})
    texts = [str(x.message) for x in said if "Give the product as one coefficient" in str(x.message)]
    assert len(texts) == (basis != "Chebyshev" and ratio > 100), texts


@pytest.mark.parametrize("D", [15, 20, 25, 30])
def test_a_coefficient_of_the_latitude_on_a_sphere_is_judged(D):
    """rho = exp(-D/2 cos(theta)) with 24 points: 5e-6, 9e-2, 1.6 and 1.3 off, and nothing was said."""
    m = cn.Model(cn.Sphere(1.0), name="sphere")
    m.scalar("u")
    m.given(rho=lambda theta: np.exp(-D / 2 * np.cos(theta)))
    m.equations(f"lap(u) - lap(rho)/rho*u - {D * D + 1}*u = 1")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="the rounding of a coefficient")
        warnings.filterwarnings("ignore", message="equation 0 multiplies two or more coefficients of the latitude")
        with pytest.raises((RankError, CorrectnessWarning), match="the rounding of a coefficient.* moves u"):
            m.solve((6, 24))


@pytest.mark.parametrize("axis", [0, 1])
def test_what_a_series_loses_keeps_its_parity(axis):
    from conatus.discretize.rounding import Perturbation
    c = np.outer(np.exp(-0.5 * np.arange(12.0)), [1.0, 2.0, 3.0])
    c[1::2] = 1e-18
    c = c if axis == 0 else c.T
    lost = [0.0]
    moved = np.moveaxis(Perturbation(0, lost=lost).stopped(c, axis) - c, axis, 0)
    assert np.all(moved[1::2] == 0) and np.all(moved[10] != 0) and np.all(moved[:9] == 0) and lost[0] > 0


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("D", [22, 26])
def test_an_unknown_driven_by_the_coefficient_alone_is_judged_on_the_answer(D, unit):
    """lap(v) - v = unit dz(rho)/rho u, u known well: nothing but v can say it. The figure of a random right-hand side
    was 57 times too small for such an unknown at D = 26."""
    m, ref = (cn.Model(cn.Box(z=cn.walls(0, 1)), name="driven") for _ in range(2))
    for x, r in ((m, "dz(rho)/rho"), (ref, f"(-{D})")):
        x.scalar("u")
        x.scalar("v")
        x.given(f=lambda z: np.cos(3 * z), **({"rho": lambda z: np.exp(-D * z)} if x is m else {}))
        x.equations("lap(u) = f", f"lap(v) - v - {unit!r}*{r}*u = 0")
        x.at("walls", u=0, v=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            got = m.solve(32)
        except RankError as e:
            assert re.search("the rounding of a coefficient.* moves v", str(e))
            return
    text = next(str(x.message) for x in w if re.search("the rounding of a coefficient.* moves v", str(x.message)))
    exact = ref.solve(32).grid("v")
    off = np.abs(got.grid("v") - exact).max() / np.abs(exact).max()
    assert off <= float(re.search(r"moves v by about (\S+) of", text)[1]), (off, text)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_an_unknown_that_is_zero_is_not_refused(unit):
    """v has no source; w has two that cancel, u and p being the same function."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="zero")
    for n in "uvpw":
        m.scalar(n)
    m.given(rho=lambda z: np.exp(-3 * z), f=lambda z: np.cos(3 * z))
    m.equations("lap(u) - dz(rho)/rho*u = f", "lap(p) - dz(rho)/rho*p = f", "lap(v) - dz(rho)/rho*v = 0",
                f"lap(w) - dz(rho)/rho*w - {unit!r}*u + {unit!r}*p = 0")
    m.at("walls", u=0, p=0, v=0, w=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        got = m.solve(32)
    assert np.abs(got.grid("v")).max() == 0 and np.abs(got.grid("w")).max() <= 1e-13 * unit


def on_a_sphere(D, text="lap(rho)/rho*u"):
    m = cn.Model(cn.Sphere(1.0), name="sphere")
    m.scalar("u")
    m.given(rho=lambda theta: np.exp(-D / 2 * np.cos(theta)))
    m.equations(f"dt(u) - lap(u) + {text} = 0")
    return m.linearize(about={"u": lambda phi, theta: 0 * theta})


def test_products_cut_on_a_sphere_are_said():
    """At a ratio of 3e6 with 48 points `values` held a false growing mode, and nothing was said."""
    with pytest.warns(CorrectnessWarning, match="coefficients of the latitude on one term, and rho varies"):
        on_a_sphere(15).eigenvalues((6, 48), m=0)


@pytest.mark.parametrize("D, text", [(0.5, "lap(rho)/rho*u"), (5, "lap(rho)/rho*u"), (12, "rho*u")])
def test_an_ordinary_sphere_is_silent(D, text):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        on_a_sphere(D, text).eigenvalues((6, 24), m=0)
    assert not [x for x in w if "latitude" in str(x.message)]


def test_ordinary_coefficients_ask_for_no_other_matrices(monkeypatch):
    """The eigenvalues of a mild coefficient are judged on its values; those of a steep one with matrices."""
    from conatus.discretize.plan import Plan
    seen, old = [], Plan._at_rounding_distance
    monkeypatch.setattr(Plan, "_at_rounding_distance", lambda *a, **k: seen.append(1) or old(*a, **k))
    for D, asked in ((3, False), (24, True)):
        seen.clear()
        stratified(D, time=True).linearize(about={"u": lambda z: 0 * z}).eigenvalues(32)
        assert bool(seen) == asked, D
    for g in (lambda z: z - 0.5, lambda z: 1 - (2 * z - 1)**2, lambda z: np.cos(2 * np.pi * z)):     # with a zero
        seen.clear()
        m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="mild")
        m.scalar("u")
        m.given(g=g)
        m.equations("dt(u) - lap(u) + g*u = 0")
        m.at("walls", u=0)
        m.linearize(about={"u": lambda z: 0 * z}).eigenvalues(33)
        assert not seen


def joined(D, N, mirror, given):
    """(figure in the warning or None, true error): lap(u) - dz(rho)/rho*u = f on walls(0, 0.9, 1), or its mirror image."""
    def s(z):
        return 1 - z if mirror else z
    m = cn.Model(cn.Box(z=cn.walls(0, 0.1, 1) if mirror else cn.walls(0, 0.9, 1)), name="joined")
    m.scalar("u")
    if given:
        m.given(r=lambda z: -D + 0 * z)
    else:
        m.given(rho=lambda z: np.exp(-D * s(z)))
    m.given(f=lambda z: (D - 9) * np.sin(3 * s(z)))
    m.equations("lap(u) " + ("- r*u" if given else "+ dz(rho)/rho*u" if mirror else "- dz(rho)/rho*u") + " = f")
    m.at("bottom", u=float(np.sin(3 * s(0.0))))
    m.at("top", u=float(np.sin(3 * s(1.0))))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve((N[::-1] if mirror else N,))
    said = [re.search(r"moves u by about (\S+) of its size", str(x.message)) for x in w]
    exact = np.sin(3 * s(np.ravel(sol.coordinate("z"))))
    off = np.abs(np.ravel(sol.grid("u")) - exact).max() / np.abs(exact).max()
    return next((float(x[1]) for x in said if x), None), off


@pytest.mark.parametrize("D, N", [(22, (24, 32)), (30, (32, 32)), (34, (32, 32))])
def test_what_every_piece_of_an_axis_loses_is_counted(D, N, monkeypatch):
    """The long piece, which loses most, is the first one, then the last. Solved in spite of the refusal: 2.4e-4, 3.1e-4 and 0.46
    off; only the last piece counted, the first of each pair stated 3e-8, 1e-4 and 3e-2."""
    monkeypatch.setattr(conditioning, "SOLVE_REFUSED", np.inf)
    (one, off), (two, off2) = joined(D, N, False, False), joined(D, N, True, False)
    assert off <= one and off2 <= two and 0.1 < one / two < 10, (one, off, two, off2)
    for mirror in (False, True):
        figure, off = joined(D, N, mirror, True)
        assert figure is None and off < 1e-9


def test_what_a_series_loses_piece_by_piece_and_component_by_component():
    even, odd = np.zeros(12), np.zeros(12)
    even[::2] = odd[1::2] = (1 + np.arange(6.0))**-4
    for c, axis, pieces, moved in (
            (np.r_[even, odd], 0, (12, 12), [10, 21, 23]), (np.stack([even, odd], 1), 0, None, [19, 20, 23]),
            (np.stack([even, odd]), 1, None, [10, 21, 23]), (even, 0, None, [10])):
        changed = Perturbation(0, lost=[0.0]).stopped(c, axis, pieces) != c
        assert list(np.flatnonzero(changed)) == moved
