# Continuation and bifurcations

Branches of solutions followed through folds by pseudo-arclength, with branch points, Hopf points, cycles and codimension-two curves located on the way.

Pseudo-arclength continuation follows a curve of solutions $G(x, p) = 0$ by stepping along its
tangent and correcting with Newton on the bordered system. The bordered matrix stays nonsingular
at a simple fold, so the branch can be followed around it. Events (folds, branch points, Hopf
points) are detected by a sign change of a test function between two points and located by a
secant in arclength.

## A nonlinear boundary-value problem

The Bratu problem $u'' + \lambda e^u = 0$, $u(\pm 1) = 0$, written natively and compiled at a
declared resolution:

```{literalinclude} _check.py
:language: python
:start-after: "[cont-model]"
:end-before: "[/cont-model]"
:dedent: 4
```

`dealias=1` is declared here: `exp(u)` is not a polynomial nonlinearity, so no padding makes it
exact. Newton works on the exact Jacobian of the discretised problem:

```{literalinclude} _check.py
:language: python
:start-after: "[cont-newton]"
:end-before: "[/cont-newton]"
:dedent: 4
```

## Following the branch through the fold

```{literalinclude} _check.py
:language: python
:start-after: "[cont-branch]"
:end-before: "[/cont-branch]"
:dedent: 4
```

Every step-size rule is in `ContinuationSettings`: initial, minimum and maximum steps, adaptation
factor, Newton budget and tolerance, the finite-difference step of $\partial_p G$ (or `None` when
exact derivatives exist).

## Bifurcations of a dynamical system

For a system of ODEs, or a PDE reduced to one by `ir_system`, Conatus computes the exact Jacobian,
$\partial_p G$ and the multilinear forms used by the normal forms.

```{literalinclude} _check.py
:language: python
:start-after: "[cont-ode]"
:end-before: "[/cont-ode]"
:dedent: 4
```

## Branch switching, Hopf points and cycles

```{literalinclude} _check.py
:language: python
:start-after: "[cont-switch]"
:end-before: "[/cont-switch]"
:dedent: 4
```

At a symmetry-breaking pitchfork the symmetry is declared (`symmetry=S`) and the branch point is
classified. At a Hopf point the first Lyapunov coefficient decides between sub- and
supercritical; the cycles born there are continued by orthogonal collocation on a declared mesh.
A branch of cycles can also start from any orbit given as a collocation state `z0` (the mesh
values, the period and the parameter):
`continue_orbits(PeriodicOrbitProblem(system, "r", mesh), z0, settings)`, with the same tests
(`"lpc"`, `"pd"`, `"ns"`, `"bpc"`) and `explain()`. With `remesh_every=`, each point keeps the
mesh it was computed on in `point.data["mesh"]`; read an earlier point on its own mesh with
`problem.on_mesh(point.data["mesh"]).residual(point.z)`.

Events other than folds are located on the sign change of their test function, to a bracket
narrower than `crossing_tol` times the step; `event.explain()` prints the bracket and the factor
that changed sign. When the number of eigenvalues across the stability boundary changes by more
than the located events explain (two crossings in one step), the step is bisected; a double
crossing at one point is reported as an `"unresolved crossing"` event with `converged=False`.

**Free phase or conserved quantity.** When the equations have a continuous symmetry (a rotation, a
translation) that moves the state, or keep a quantity, one eigenvalue is zero all along the branch. (The state
at rest, which a rotation does not move, has no such eigenvalue.) Its computed sign is rounding, and
`continue_equilibria` can then report converged events where nothing crosses, or miss some; a
`CorrectnessWarning` says so. Remove the free direction and run again:

- *A rotation.* For $x^2 + y^2 = p$ started at $(x_0, y_0)$, add $\varphi\,(y, -x)$ to the equations of $(x, y)$, with
  $\varphi = (x_0 y - y_0 x)/(x_0^2 + y_0^2)$. It is zero at the start phase and gives the phase a decay rate near 1
  (multiply it by a typical rate of your problem). When several pairs turn together, add $\varphi\,(y_k, -x_k)$ to
  **every** pair, with the same $\varphi$, measured on one pair that stays away from zero along the branch. A pair
  that turns $m$ times as fast as that one gets both its terms multiplied by $m$. For a pair that turns the
  other way, $m$ is negative. With the term on one pair only, or
  without the factor $m$, crossings can disappear without a message. Divide by $x_0^2 + y_0^2$, a constant, never by
  the parameter. In doubt about an event, restart from the last point before it with that point as the new start: a
  true one is found again.
- *Afterwards*, evaluate your own right side, without the term, at the points of the curve. If it is not zero,
  the state has started to turn: those points are rotating states, not equilibria of your equations.
- *A quantity that is kept.* For $x + y = C$, add $-(x + y - C)$ to one of the two equations. For $x - y = C$, add
  $-(x - y - C)$ to the equation of $x$; in the equation of $y$ it would make the difference grow. For a state $z$ that
  never changes, solve $dz/dt = -(z - z_0)$.
- *A subspace*, here the line $y = 0$, leaves the phase out, but it shows only the crossings inside it: those
  that break its symmetry are missed without a message.

A phase that is held only weakly, such as a pattern on a coarse difference grid, has the same fault and may give no
message.

## Codimension two

```{literalinclude} _check.py
:language: python
:start-after: "[cont-codim2]"
:end-before: "[/cont-codim2]"
:dedent: 4
```

Fold and Hopf curves are continued in two parameters; codimension-two points on them
(Bogdanov–Takens, cusp, generalized Hopf) are reported as events.

Amplitude equations (`amplitude_equation`, `ginzburg_landau`) reduce a PDE near onset to its
Landau or Ginzburg–Landau form; tutorial {doc}`../../tutorials/10_bifurcations` checks them on
Swift–Hohenberg.

**See also:** tutorials {doc}`../../tutorials/04_bratu` and {doc}`../../tutorials/10_bifurcations`;
{doc}`ContinuationSettings <../../api/_generated/_stubs/conatus.expert.ContinuationSettings>`, {doc}`NLBVPContinuation <../../api/_generated/_stubs/conatus.expert.NLBVPContinuation>`,
{doc}`continue_equilibria <../../api/_generated/_stubs/conatus.expert.continue_equilibria>`, {doc}`branch_switch <../../api/_generated/_stubs/conatus.expert.branch_switch>`,
{doc}`continue_codim2 <../../api/_generated/_stubs/conatus.expert.continue_codim2>`, {doc}`normal_form <../../api/_generated/_stubs/conatus.expert.normal_form>`.
