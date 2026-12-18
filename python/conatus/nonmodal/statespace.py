"""From the descriptor pencil M x' + L x = 0 to the generator on the admissible states.

Two generators, named by ``state_space(desc, generator=...)``:

``"galerkin"`` (default since 0.5.1): the Galerkin projection of the operator table of the
``ModalSystem`` on the admissible states (boundary and constraint rows hold), in the declared
energy (``galerkin.py``). Its numerical range is that of the operator on those states, so
‖e^{tÃ}‖ ≤ e^{ω t} with ω ≤ the energy-method rate, and G(t) converges with N at every t.

``"tau"``: the tau pencil itself. The tau discretization of an incompressible problem is a DAE:
continuity, boundary rows and taus have no mass, and the pencil (−L, M) has infinite eigenvalues.
The dynamics lives on the right deflating subspace of the *finite* eigenvalues, taken from an
ordered generalized Schur form (QZ, unitary, no eigenvectors):

    (−L) Z = Q S,   M Z = Q T,   finite eigenvalues first  =>  x = Z₁ q,   T₁₁ q' = S₁₁ q.

The energy of x is ‖F C Z₁ q‖² (C selects the state columns, F the Cholesky factor of the exact
Gram); with the thin QR F C Z₁ = Q_e R_e, the coordinates q̃ = R_e q are energy-orthonormal and

    Ã = R_e T₁₁⁻¹ S₁₁ R_e⁻¹,     ‖(z − A)⁻¹‖_E = ‖(z − Ã)⁻¹‖₂,   ‖e^{tA}‖_E = ‖e^{tÃ}‖₂.

The finite/infinite split is the one of ``solve_dense`` (numerical rank of M on the balanced
pencil; a regular pencil with M = I has no infinite eigenvalue however large its roots); the
mandatory ``infinite_tol`` (|β| ≤ infinite_tol·|α| in the eigenvalue unit) is compared with it and
a disagreement is warned. The gap between the largest finite and the smallest infinite |λ| is
reported, and a split with a gap under 1e4 is refused. The tau rows are not energy-consistent:
the numerical abscissa of this generator grows like N⁴ and G(t) at short times is that of the
tau polynomial, not of the problem (before 0.5.1 it was the only generator);
``energy_growth`` and ``max_growth`` on it warn above the energy-method bound.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from ..errors import OptionError
from .pencil import reduce_pencil
from .system import Descriptor
from .._repr import compact_repr

__all__ = ["StateSpace", "state_space"]


@dataclass
class StateSpace:
    """Generator Ã in energy-orthonormal coordinates, with the maps back to state coefficients."""
    __repr__ = compact_repr   # one line, arrays by shape

    A: np.ndarray                  # Ã (k × k)
    to_state: np.ndarray           # state coefficients = to_state @ q̃   (= C Z₁ R_e⁻¹)
    descriptor: Descriptor
    n_infinite: int
    gap: float                     # min |λ_inf| / max |λ_fin|
    cond_Re: float                 # condition number of R_e (energy vs unitary coordinates)
    infinite_tol: float | None
    generator: str = "tau"         # "galerkin" (energy-consistent) or "tau" (the tau pencil)
    note: str = ""                 # how the generator was built (explain)

    @property
    def k(self) -> int:
        return self.A.shape[0]

    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.A)

    def schur(self):
        """Complex Schur form Ã = U T Uᴴ (cached): the matrix functions of Ã work on T."""
        if not hasattr(self, "_schur"):
            T, U = sla.schur(self.A, output="complex")
            self._schur = (T, U)
        return self._schur

    def explain(self) -> str:
        d = self.descriptor
        restricted = getattr(self, "restricted", None)
        cut = (f"; restricted to Re λ > {restricted[0]:g} ({restricted[1]} of {restricted[2]} "
               "directions)" if restricted else "")
        if self.generator == "galerkin":
            tol = ("" if self.infinite_tol is None else
                   f"; infinite_tol = {self.infinite_tol:g} not used (no QZ split)")
            return (f"StateSpace of '{d.system.name}' (N = {d.N}): energy-consistent Galerkin "
                    f"generator on {self.k} admissible directions ({self.note}){tol}{cut}; "
                    "energy-orthonormal coordinates; norms of resolvent and exponential are "
                    "2-norms of the generator here, and G(t) <= exp(2 omega t) with omega the "
                    "energy-method rate of the discretized states.")
        return (f"StateSpace of '{d.system.name}' (N = {d.N}): tau generator, {self.k} finite "
                f"eigenvalues kept, {self.n_infinite} infinite removed (numerical rank of M on "
                f"the balanced pencil, the rule of solve_dense; infinite_tol = "
                f"{self.infinite_tol:g} compared with it, a disagreement warned; gap "
                f"{self.gap:.2e}); energy-orthonormal coordinates (cond R_e = {self.cond_Re:.2e})"
                f"{cut}; norms of resolvent and exponential are 2-norms of the generator here. "
                "The tau rows are not energy-consistent: G(t) at short times and the resolvent at "
                "large |z| include the work of the tau polynomial (generator='galerkin' does not).")


GENERATORS = ("galerkin", "tau")


def state_space(desc: Descriptor, *, infinite_tol: float | None = None,
                generator: str = "galerkin") -> StateSpace:
    """Reduce M x' + L x = 0 to q̃' = Ã q̃ in energy-orthonormal coordinates (see module doc).

    ``generator="galerkin"`` (default): energy-consistent, from the operator table; no QZ split,
    ``infinite_tol`` is not needed (recorded if given). ``generator="tau"``: the tau pencil,
    ``infinite_tol`` mandatory (compared with the numerical-rank split, a disagreement warned)."""
    if generator not in GENERATORS:
        raise OptionError(f"generator={generator!r}: expected one of {GENERATORS}",
                          fix="generator='galerkin' (energy-consistent) or 'tau' (the tau pencil)")
    if infinite_tol is not None:
        import math
        import numbers
        if isinstance(infinite_tol, (bool, np.bool_)) or not isinstance(infinite_tol, numbers.Real) \
                or not math.isfinite(float(infinite_tol)) or not float(infinite_tol) > 0:
            raise OptionError(f"infinite_tol={infinite_tol!r} must be a finite number > 0",
                              fix="infinite_tol=1e-10, for example")
        infinite_tol = float(infinite_tol)
    if generator == "galerkin":
        from .galerkin import galerkin_generator
        g = galerkin_generator(desc)
        return StateSpace(g.A, g.to_state, desc, 0, float("inf"), 1.0, infinite_tol,
                          "galerkin", g.explain())
    if infinite_tol is None:
        raise OptionError("state_space(generator='tau') needs infinite_tol (declared: compared "
                          "with the finite/infinite split of the QZ pairs)",
                          fix="state_space(desc, generator='tau', infinite_tol=1e-10)")
    At, to_state, n_inf, gap, cond = reduce_pencil(desc.M, desc.L, desc.cols, desc.energy_factor(),
                                                   infinite_tol=infinite_tol)
    return StateSpace(At, to_state, desc, n_inf, gap, cond, infinite_tol, "tau",
                      "ordered QZ of the tau pencil")
