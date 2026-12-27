# Equations

A model is written as on paper: unknowns, parameters, known fields and equations in text, with
terms on whichever side you like.

```python
import numpy as np
import conatus as cn

m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(-0.5, 0.5)),
             name="Rayleigh-Benard 2D", Ra=2500, Pr=1)      # parameters by keyword
u, p, T = m.velocity("u"), m.pressure("p"), m.scalar("T")
m.equations("""
    momentum:   dt(u) + grad(p) - Pr*lap(u) = Pr*Ra*T*ez - u·grad(u)
    continuity: div(u) = 0
    heat:       dt(T) - lap(T) = -u·grad(T)
""")
m.at("bottom", u=0, T=+0.5)
m.at("top", u=0, T=-0.5)
print(m.explain())
```

## Declarations

| Call | Declares |
|---|---|
| `cn.Model(geometry, name=..., Ra=2500, ...)` | the model and its parameters (numbers, by keyword); later `m.Ra = 3000` or `m.params["Ra"] = 3000` (declared names only, checked), or `m.simulate(..., Ra=3000)` for one run |
| `m.scalar("T")`, `m.vector("B")` | an unknown |
| `m.velocity("u")`, `m.pressure("p")` | a vector and a scalar unknown with a role that Conatus checks (incompressibility, {doc}`boundary_conditions`) |
| `m.given(U=lambda y: 1 - y**2)` | a known field; the argument names say which coordinates it depends on. A vector: `m.given(rank=1, W=lambda theta, r: [r*np.sin(theta), 0, 0])`, one value per component |
| `m.define("L2(f) = dy(dy(f)) - alpha**2*f")` | a named operator, substituted where it is used |
| `m.function("g", np.tanh, derivative=...)` | a pointwise function of a scalar field, used as `g(u)`; without `derivative` linearization and Newton are refused |
| `m.eigenvalue("c", growth="imag")` | the model is an eigenvalue problem in `c`; `growth=` declares how a mode grows (`"imag"`: phase speed of $e^{i\alpha(x-ct)}$, `"real"`: rate of $e^{st}$); left out, 0.1 and 0.2 guess from the name (`c` → Im, `s` → Re) with a `DefaultChoiceWarning`, required from 0.3 |
| `m.equations("...")` | equations, one per line, optionally labelled `name:` |
| `m.at("bottom", T=0)` | boundary conditions ({doc}`boundary_conditions`) |

Every unknown is declared before the equations. Names are checked: a name already used, a
coordinate name, an operator name or a name starting with `tau_` is refused.

A callable given by `m.given` is called on the grid to build the problem. `m.solve` and `m.simulate`
then call it up to eleven more times per direction, off the grid, to check that the grid represents
it. The check runs along two lines per direction. A feature narrower than its points, or off the two lines, can be missed: `sol.explain()` says so and names the width
(3.8e-4 on `walls(-1, 1)`). A difference above 1 % of the variation of the data at any point is
warned; `sqrt(z)` at a wall is warned too, although its solution is accurate. The check compares the variation of the callable (its mean removed), and every callable is
checked, also one that is small beside the others. Those calls do not change the computed values. The global NumPy and Python random states are
restored. A callable that holds a random generator, gives two different answers at the same points,
or takes more than one second per evaluation is not checked, and the `explain()` of a solve says so. A callable that
counts its own calls sees the extra ones. On the disk, annulus, pipe, sphere, shell and ball the check
runs along phi (and z on a pipe); the `explain()` of a solve says that the radial and theta
directions are not sampled. On a mapped box it runs along the periodic directions and the mapped
vertical. Wall values that are zero in exact arithmetic but come out as rounding (about 1e-17) are named by
`explain()` and not warned. On a line or half line a coefficient that does not decay is not checked: a structure of it
that lies wholly between two grid points is missed, and `explain()` only says that it does not decay.

A function of your own enters the equations by its name. It is evaluated on the dealiased grid
(not alias-free, as `explain()` says), and takes and returns arrays (CuPy arrays on the GPU):

```python
import numpy as np
import conatus as cn

m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="damped by tanh", eps=0.1)
m.scalar("u")
m.function("g", np.tanh, derivative=lambda u: 1 - np.tanh(u)**2)
m.equations("dt(u) - eps*lap(u) = -g(u)")
sim = m.simulate(N=32, scheme="RK443", dt=1e-2).initial(u=lambda x: np.sin(x))
sim.run(steps=20)
```

## The kind of problem follows from the equations

| The equations contain | Problem | Solve with |
|---|---|---|
| `dt(...)` | evolution (IVP) | `m.simulate(N=..., scheme=..., dt=...)` ({doc}`timesteppers`) |
| a declared eigenvalue | eigenvalue problem | `m.eigenvalues(N=...)` ({doc}`dynamics/index`) |
| neither, linear | boundary-value problem | `m.discretize(N).solve()` |

A small residual does not show that a linear boundary-value solution is resolved, since it measures the
discrete system. So `solve()` also measures the spectral tail of each unknown along each direction: above
`SOLVE_TAIL_TOL` it issues an `UnderResolvedWarning`, and `sol.explain()` prints the tail in every case.
It never changes `N`: `resolution_report(sol.plan, sol)` estimates how many modes are needed. A tail is a
necessary sign of convergence, not a proof. A direction below 8 mode numbers is not judged, and warned when its last coefficient is above
`SOLVE_SHORT_LAST` (the larger of the last two from 5 modes on). On 4 modes a symmetric wall layer stays
without a warning: its coefficients look like those of `1 - z**2`, which is exact there. On the line and half line, change the `scale=` of the basis before raising `N`. A compound
axis is judged piece by piece, a mapped domain along its mapped coordinate. Every unknown and every datum is judged on its own size,
so a large unknown does not hide an unresolved small one. One whose values are measured to be rounding, or that
is below `1e-10` of an unknown its equations couple it to, is not judged, and `explain()` says so.
On an axis mapped to an infinite interval, a solution that decays slowly has coefficients that fall slowly
too: the part left out is then much larger than the tail. It is estimated from the coefficients and by
solving the same system cut to 7/8, 3/4 and 9/16 of its modes. A warning needs these estimates above the
level, and gives a number when they agree within a factor of 5.
On a Cartesian domain the right-hand side is read too, above `SOLVE_DATA_TAIL_TOL`, because integrating
a step in the data can leave a small tail on the solution and wrong values. A solution with real content
in the last 10 % of its modes is warned even if it is exact there, such as a polynomial of degree `N - 1`
or a Fourier mode just below Nyquist.

Conditions are counted from the order the values of this call leave. With `nu = 0`,
`nu*dz(dz(u)) - u = 1` has order 0 along `z`, so two wall conditions are refused with a
`BoundaryConditionError`. The same holds for any coefficient that vanishes or terms that cancel, on boundary-value, evolution and
eigenvalue models. A pencil from `m.parametric` is compiled at its non-zero nominal value and its later
points are not counted again, so compare with `m.eigenvalues(N, nu=...)` at a point where a term vanishes.

An evolution model also gives its linear stability problem: `m.linearize(about={u: 0, T: lambda z: -z})`
returns normal modes $\propto e^{st}$ about that base state.

## Which terms are implicit

In an evolution problem you do not split the terms into a left and a right side. Conatus does it,
term by term, with one rule: a term **linear** in the unknowns (constant coefficients,
parameters, given fields) is treated implicitly; a **nonlinear** term or a source is explicit.
A term changes side with its sign, and `explain()` prints where each one went:

```text
Term placement (IMEX split, automatic; override with implicit(...) / explicit(...)):
  [0] momentum
      implicit  grad(p)   (linear, constant coefficients)
      implicit  dt(u)   (linear, constant coefficients)
      implicit  -Pr*lap(u)   (linear, constant coefficients)
      implicit  -T*Ra*Pr*ez   (linear, constant coefficients; moved from the right side)
      explicit  -dot(u, grad(u))   (nonlinear, degree(s) [2] in the unknowns)
```

To override the rule, wrap a whole term: `explicit(-u)` treats a linear reaction explicitly,
`implicit(...)` forces a term implicit (refused on a nonlinear term).

## Syntax

| Written | Meaning |
|---|---|
| `dt grad div lap curl dot cross outer integ` | time derivative and vector calculus in the geometry's coordinates |
| `dx(u)`, `dz(u)`, `dr(u)` | partial derivative along a coordinate (`d` + its name) |
| `ex`, `ez` | Cartesian unit vectors (`e` + a coordinate name) |
| `u·grad(u)` or `u@grad(u)` | contraction (dot product); `·` and `−` are accepted |
| `u(z=0)`, `integ(p)` | trace at a point; integral over the domain |
| `exp log sin cos tanh sqrt abs sign` | pointwise functions (reported as not alias-free) |
| `u[0]`, `pi`, `1j`, `2.5e-3` | a component; numbers |

Precedence is Python's: `-u·grad(u)` is the product of `-u` and `grad(u)`. A line ending with an
operator or an open parenthesis continues on the next line; `#` starts a comment. The string is
not passed to `eval`: a small parser reads it, and each name is looked up among your
declarations.

## Errors point at the column

```text
UndeclaredVariableError: name 'lapp' is not declared
  where: dt(T) - lapp(T) = 0
                 ^ (column 9)
  fix:   ... Did you mean 'lap' or 'kappa'?

EquationSyntaxError: unexpected 'lap': an operator is missing
  where: dt(T) - kappa lap(T) = 0
                       ^ (column 15)
  fix:   write '*' for a product (Pr*lap(T), 2*u), '+' or '-' between terms
```

Conatus does not apply the suggestion for you. A product of two vectors written `u*u` is refused
(write `u·u` or `outer(u, u)`). Spellings that Conatus does not have, such as `trace(grad(u))`,
are refused with the equivalent form (`div(u)`).

## Behind the text

The same strings are accepted by the expert layer (`problem.add_equation("...")`), where each one is
parsed into exactly the expression the Python operators would build. `conatus.ir.parse.GRAMMAR`
is the full grammar, and `to_string(eq)` writes an equation back as text that parses to the same
expression ({doc}`operators`). The parser is also available on its own: `cn.parse_equation`
reads `"lhs = rhs"` and `cn.parse_expr` one expression, against the names you pass (a mapping, a
problem, or a list of fields and parameters):

```python
import conatus as cn
from conatus.expert import CartesianCoordinates, Chebyshev, Domain, Field, Parameter

cs = CartesianCoordinates("x"); x = cs["x"]
u = Field("u", Domain(cs, [Chebyshev(x, 16, (-1, 1), dealias=3/2)]))
nu = Parameter("nu", 0.1)
eq = cn.parse_equation("dt(u) - nu*lap(u) = -u*dx(u)", dict(u=u, nu=nu))
print(eq)                                   # dt(u) - nu*lap(u) = -u*dx(u)
print(cn.parse_expr("u*dx(u)", [u]))        # an IR expression: u*dx(u)
```
