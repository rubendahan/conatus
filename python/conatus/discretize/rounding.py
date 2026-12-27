"""Rounding of an expression of known data, measured by evaluating it again with perturbed values.

``dz(dz(U))``, ``lap(U)`` and ``div(grad(U))`` are one coefficient. A bound written per kind of node (N^2 for
a derivative along one axis, nothing for a Laplacian) gives them different verdicts and misses the
metric or the height of the domain. Here the evaluator itself says what rounding becomes:

1. the expression is evaluated again, every node replaced by its value plus machine eps x its largest
   entry (component by component) x a uniform random number in [-1, 1] (:class:`Perturbation`);
2. the largest change over ``ROUNDING_DRAWS`` draws, x ``ROUNDING_SAFETY``, is the rounding of the result
   (:func:`measured_rounding`).

Derivatives, metrics, products and sums are those the evaluation uses; nothing is read from the way
the expression is written. The draws have fixed seeds and a generator of their own (the global random
state is not touched), and the perturbation is relative: the same verdict at each run and in any units.

What is measured is a rounding only while it is small beside the coefficient, or comes from derivatives alone
(:meth:`CoefficientRounding.trusted`): the logarithm of an interpolant that crosses zero changes branch
under any perturbation, and its "rounding" would excuse everything.

Limit: the values returned by a user function are data. What that function loses inside itself,
``(1e10 + f) - 1e10``, cannot be seen from its result."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import cached_property
from typing import Any

import numpy as np

from .._calls import _SOURCE
from ..errors import DiscretizationError, OptionError
from ..tolerances import (EXACT_DATA, OFFSET_ROUNDING, ROUNDING_DRAWS, ROUNDING_SAFETY,
                          ROUNDING_SMALL)

__all__ = ["Perturbation", "measured_rounding", "CoefficientRounding", "rounding_window", "data_noise", "added_terms",
           "smooth_shapes"]

_EPS = float(np.finfo(float).eps)
#: smooth changes of the data that ask how a coefficient responds, largest first: the first one it can be
#: evaluated with is taken (rho = exp(-5 z) less a tenth of its variation is negative, and has no logarithm)
_RESPONSE_CHANGES = (0.1, 0.01, 1e-3, 1e-4)
#: least share of the rounding measured on every node that the rounding of the data alone gives, for the data to
#: be its cause
_DATA_SHARE = 0.1


class Perturbation:
    """``p(a, rank)``: the array ``a`` (its first ``rank`` axes are tensor components) plus eps x the largest
    entry of each component x uniform random numbers in [-1, 1]. A component of one value is
    returned unchanged: a number shifts nothing between coefficients. ``relative``: eps x each entry instead of
    the largest one, the rounding that sampled values have; what a derivative adds then comes out by itself.
    ``radial``: the same in a curved geometry, whose radius is this axis after the component axes. Data are held
    there as coefficients: a radial ``series`` takes eps x its largest entry. One factor for all angles
    and components: nothing couples two groups, and a real vector stays real in spin components.
    ``lost`` (a list of one number): what a series loses by stopping where it stops is added too
    (:meth:`stopped`), and the largest share met is written there."""

    def __init__(self, seed: int, relative: bool = False, radial: int | None = None, lost: list | None = None) -> None:
        self.rng, self.relative, self.radial, self.lost = np.random.default_rng(seed), relative, radial, lost

    def stopped(self, c: np.ndarray, axis: int = 0, pieces: tuple | None = None,
                noise: float = 0.0) -> np.ndarray:
        """The series ``c`` (coefficients along ``axis``) with its last three coefficients changed by plus or minus the
        largest of them: what is left out after the last one has their size. A derivative then a
        division by small values amplify it as they do rounding. ``pieces``: the lengths of the series held one after
        the other along ``axis`` (joined intervals), each one changed at its own end. A series below ``noise`` is
        rounding: its share does not count."""
        if pieces is not None and self.lost is not None:
            ends, noise = np.cumsum(pieces)[:-1], 1e-13 * float(np.max(np.abs(c), initial=0.0))
            return np.concatenate([self.stopped(p, axis, noise=noise) for p in np.split(c, ends, axis=axis)], axis=axis)
        if self.lost is None or c.shape[axis] <= 6:
            return c
        last = tuple(slice(-3, None) if i == axis else slice(None) for i in range(c.ndim))
        size = np.max(np.abs(c[last]), axis=axis, keepdims=True)
        largest = float(np.max(np.abs(c)))
        if not largest > 0:
            return c
        every = np.moveaxis(np.abs(c), axis, 0)         # each component and each column has its own parity
        absent = [np.moveaxis(every[p::2].max(axis=0, keepdims=True) <= 1e-13 * every.max(axis=0, keepdims=True), 0, axis)
                  for p in (0, 1)]
        if largest > noise:
            self.lost[0] = max(self.lost[0], float(size.max()) / largest)
        c = np.array(c)
        sign = self.rng.choice([-1.0, 1.0], [3 if i == axis else 1 for i in range(c.ndim)])
        here = np.concatenate([absent[(c.shape[axis] - 3 + k) % 2] for k in range(3)], axis=axis)
        c[last] += size * np.where(here, 0.0, sign)     # an even series stays even: a declared symmetry holds
        return c

    def __call__(self, a: np.ndarray, rank: int = 0, series: bool = False) -> np.ndarray:
        a = np.asarray(a)
        grid = tuple(range(rank, a.ndim))
        if a.dtype.kind not in "fc" or int(np.prod(a.shape[rank:])) <= 1 or not a.size:
            return a
        if self.radial is not None:
            r = rank + self.radial
            size = np.take_along_axis(a, np.argmax(np.abs(a), axis=r, keepdims=True), axis=r) if series else a
            a = a + _EPS * size * self.rng.uniform(-1.0, 1.0, [n if i == r else 1 for i, n in enumerate(a.shape)])
            if not series:
                return a
            a = self.stopped(a, r)                      # a ball, a shell: the degrees l end too
            return self.stopped(a, r - 1) if self.radial == 2 else a
        noise = self.rng.uniform(-1.0, 1.0, a.shape)
        if a.dtype.kind == "c" and np.any(a.imag):          # a real value held as complex stays real
            noise = noise + 1j * self.rng.uniform(-1.0, 1.0, a.shape)
        if self.relative:
            return a + _EPS * np.abs(a) * noise
        return a + _EPS * np.max(np.abs(a), axis=grid, keepdims=True) * noise


@contextmanager
def _apart() -> Iterator[None]:
    """User functions met by a perturbed evaluation are called directly: their values enter no operator, so
    no record keeps them (``conatus._calls``)."""
    token = _SOURCE.set(None)
    try:
        yield
    finally:
        _SOURCE.reset(token)


def measured_rounding(evaluate: Callable[[Perturbation | None], np.ndarray], strict: bool = False) -> np.ndarray:
    """Rounding (absolute, entry by entry) of the array ``evaluate(None)``.

    ``evaluate(p)`` evaluates the expression with the perturbation ``p`` at every node (None: none), for
    instance ``ReferenceEvaluator(domain, perturb=p).evaluate(e, data, params)``, followed by whatever
    is judged (a transform, a trace, a difference of two sides). A draw that the evaluation refuses
    (the logarithm of a value at zero) is left out, or makes the rounding infinite (``strict``)."""
    ref = np.asarray(evaluate(None))
    worst = np.zeros(ref.shape)
    for seed in range(ROUNDING_DRAWS):
        try:
            with _apart():
                got = np.asarray(evaluate(Perturbation(seed)))
        except (DiscretizationError, OptionError):
            if strict:
                return np.full(ref.shape, np.inf)
            continue
        worst = np.maximum(worst, np.abs(got - ref))
    return ROUNDING_SAFETY * worst


def rounding_window(n: int) -> slice:
    """The last coefficients of a series of ``n`` whose largest rounding is that of its tail: an eighth, at
    least 6. Wider than the tail judged (3): the rounding of one coefficient of a fast transform can be the
    same number at every draw (the last one of z on 192 points), and would be measured as zero."""
    return slice(-max(6, n // 8), None)


class CoefficientRounding:
    """Rounding of the coefficients of a known coefficient of the equations, measured only when it is
    asked for (its tail is above the accepted level).

    ``evaluate``: as in :func:`measured_rounding`, returning the coefficients. ``vary(noises)``: the coefficients
    of the same expression with the data of each field ``x`` of ``noises`` replaced by ``noises[x]``
    (:func:`data_noise`). ``fields``: the given fields of the expression. ``terms``: ``vary`` of each term of
    an expression that is a sum (:func:`added_terms`). ``varies``: the sampled values are not
    all equal (read on Hermite and Laguerre axes). ``unit``: rounding of the transforms of the geometry, in
    units of that of a Chebyshev one."""

    def __init__(self, evaluate: Callable, vary: Callable, fields: Iterable = (), varies: bool = False,
                 unit: float = 1.0, terms: Iterable[Callable] = ()) -> None:
        self._evaluate, self._vary, self.varies, self.unit = evaluate, vary, varies, unit
        self._terms = tuple(terms) or (vary,)
        #: the values on the grid of an unbounded axis (families._poly_check)
        self.samples: np.ndarray | None = None
        # by name: the order of a set changes with the hash seed of the process, and with it the draws
        self._fields = sorted(fields, key=lambda x: x.name)

    @cached_property
    def level(self) -> np.ndarray:
        """Rounding of each coefficient."""
        return self.unit * measured_rounding(self._evaluate, strict=True)

    def _varied(self, vary: Callable, *noise: Any) -> np.ndarray | None:
        """``vary`` with ``data_noise((seed, i), ...)`` on the i-th field (without ``noise``: the data as given);
        None when the expression cannot be evaluated with it."""
        noises = {x: data_noise((noise[0], i), *noise[1:]) for i, x in enumerate(self._fields)} if noise else {}
        try:
            with _apart(), np.errstate(all="ignore"):
                got = np.asarray(vary(noises))
        except (DiscretizationError, OptionError):
            return None
        return got if np.all(np.isfinite(got)) else None

    def _change(self, *noise: Any) -> float:
        """Largest change of the coefficients for this noise; 0 when it cannot be evaluated."""
        old, new = self._varied(self._vary), self._varied(self._vary, *noise)
        return 0.0 if old is None or new is None else float(np.max(np.abs(new - old), initial=0.0))

    @cached_property
    def exact_data(self) -> bool:
        """True when this rounding is no larger than that of data exact to ``EXACT_DATA`` eps of their own
        variation: no constant hides anything, the coefficient is as good as its data allow."""
        worst = max(self._change(seed) for seed in range(ROUNDING_DRAWS))
        return float(np.max(self.level)) <= self.unit * ROUNDING_SAFETY * worst

    @cached_property
    def polynomial(self) -> bool:
        """True when every term of the coefficient is a polynomial of its data (``lap(U)``, ``c*dz(U)``), to
        ROUNDING_SMALL and degree 3, over smooth changes as large as the data themselves: only its derivatives
        amplify their rounding. A logarithm or a quotient is not one, unless its argument hardly varies. Smooth,
        because a derivative amplifies grid noise by N^2, and term by term: the change of ``30*lap(T)`` would
        hide that of ``E/rho`` beside it."""
        for vary in self._terms:
            steps = [self._varied(vary), *(self._varied(vary, 0, 0.25 * k) for k in range(1, 5))]
            if any(c is None for c in steps):
                return False
            largest = np.max(np.abs(steps[-1] - steps[0]), initial=0.0)
            if not np.max(np.abs(np.diff(steps, n=4, axis=0)), initial=0.0) <= ROUNDING_SMALL * largest:
                return False
        return True

    @cached_property
    def _response(self) -> float:
        """Change of the coefficient when its data change smoothly by a tenth of their variation: the size of
        what it is made of, also where the parts cancel (``dz(dz(rho)/rho)`` of an exponential is zero).
        Measured with a smaller change, and scaled back, where that one cannot be evaluated."""
        for size in _RESPONSE_CHANGES:
            change = self._change(0, size, True)
            if change > 0:
                return change * _RESPONSE_CHANGES[0] / size
        return 0.0

    def trusted(self, size: float) -> bool:
        """True when ``level`` is a rounding beside a coefficient of this size: small, that of a polynomial, or
        small beside what the coefficient responds to its data. Otherwise it says how badly the expression is
        conditioned, and excuses no tail."""
        level = float(np.max(self.level))
        return level <= ROUNDING_SMALL * size or self.polynomial or level <= ROUNDING_SMALL * self._response

    def _constant_only(self, size: float) -> bool:
        """True when a large constant in the data, and nothing else, makes ``level`` more than a rounding
        (``exp(U - U0)`` with U0 = 1e10), or a large linear part (``exp(U - c*z)``). Two measures on the data
        alone: noise of eps x their largest value gives ``level`` again, to ``_DATA_SHARE`` (else the expression loses its digits by itself, ``1 - tanh(k*T)`` near
        1); noise of ``EXACT_DATA`` eps x their variation gives a rounding (else it amplifies any error of its
        data, ``1/rho`` where rho is small). A coefficient no larger than ``level`` is not one."""
        old = self._varied(self._vary)

        def moved(part: str) -> float | None:
            """Largest change over the draws; None when one cannot be evaluated."""
            new = [self._varied(self._vary, seed, None, False, part) for seed in range(ROUNDING_DRAWS)]
            if old is None or any(c is None for c in new):
                return None
            return self.unit * ROUNDING_SAFETY * max(float(np.max(np.abs(c - old), initial=0.0)) for c in new)
        level = float(np.max(self.level))
        whole, variation = moved("value"), moved("variation")
        return (whole is not None and variation is not None and level < size
                and whole >= _DATA_SHARE * level and variation <= ROUNDING_SMALL * size)

    def piece(self, part: slice) -> CoefficientRounding:
        """The rounding of a part of the coefficients (one piece of a compound interval)."""
        return CoefficientRounding(lambda p: self._evaluate(p)[part], lambda noises: self._vary(noises)[part],
                                   self._fields, self.varies, self.unit,
                                   [lambda noises, vary=vary: vary(noises)[part] for vary in self._terms])

    def verdict(self, tail: float, tail_level: float, variation: float, level: float, constant: float,
                accepted: float) -> str:
        """What a tail above the ``accepted`` one means: "refused", "rounding" or "hidden".

        ``tail`` (absolute) and ``variation`` (the largest coefficient but the constant one) are compared
        with their own roundings ``tail_level`` and ``level``. A variation that is seen and whose tail is above
        the rounding is refused, and so is any tail when the rounding found is not one (:meth:`trusted`), unless a
        large constant in the data is all that makes it so: "hidden".
        Otherwise it is "rounding" when nothing is lost: no variation is seen and the rounding is negligible
        beside the constant part, or the data are exact (``exact_data``) and the rounding is one beside the
        variation too. "hidden" else: a large constant in the data may hide an unresolved part."""
        seen = variation > level
        size = max(variation, constant)
        if seen and tail > tail_level:
            return "refused"
        if not self.trusted(size):
            return "hidden" if self._constant_only(size) else "refused"
        if not seen and variation <= accepted * constant:
            return "rounding"
        if self.exact_data and self.trusted(variation):
            return "rounding"
        return "hidden"


def added_terms(f: Any) -> list:
    """The terms of the coefficient ``f`` that hold data, a product with a sum distributed: ``K*(a + b)`` gives
    ``K*a`` and ``K*b``. Empty when there is only one."""
    from ..ir import expr as E

    def split(x: Any) -> list:
        if isinstance(x, E.Add):
            return [t for a in x.args for t in split(a)]
        if isinstance(x, E.Mul):
            i = next((i for i, a in enumerate(x.args) if isinstance(a, E.Add)), None)
            if i is not None:
                return [t for a in x.args[i].args for t in split(E.mul(*x.args[:i], a, *x.args[i + 1:]))]
        return [x]
    terms = [t for t in split(f) if t.free_fields()]
    return terms if len(terms) > 1 else []


def smooth_shapes(shape: tuple, constant: tuple, axis: int) -> np.ndarray:
    """The functions of degree 0 to 3 as coefficient arrays of this ``shape``: 1 at the index ``constant``, moved
    by the degree along ``axis``."""
    out = np.zeros((min(4, shape[axis]), *shape))
    for k, d in enumerate(out):
        d[(*constant[:axis], k, *constant[axis + 1:])] = 1.0
    return out


def data_noise(seed: tuple, size: float | None = None, variation: bool = False, part: str = "") -> Callable:
    """``noise(a, coefs, constant, linear, shapes)``: the data ``a`` (component axes first) changed at random.
    Without ``size``: by uniform numbers in [-1, 1] x ``EXACT_DATA`` eps x the variation of each component,
    or, for ``part`` = "value", eps x its largest coefficient. ``part`` = "variation": the size of what is
    beyond the constant and linear ones, however small (the first iterate of Newton from U = U0, the z of U - c*z).
    With it, smoothly: by the functions ``shapes`` (of degree 0 to 3, without component axes) x such numbers x
    ``size`` x the largest coefficient of each component or, with ``variation``, the largest beyond its constant.

    The variation of the first form is the largest of the coefficients ``coefs`` (same component axes) beyond the constant and
    linear ones, at the indices ``constant`` and ``linear`` of their other axes: a derivative removes both, so
    neither says how well the rest is known. Data that are linear, or constant, up to a few ulps are taken
    with the size of that part."""
    rng = np.random.default_rng(seed)

    def noise(a, coefs, constant, linear, shapes):
        a, b = np.asarray(a), np.abs(coefs)
        rank = b.ndim - len(constant)
        grid = tuple(range(rank, b.ndim))
        whole = np.max(b, axis=grid)
        scale = whole
        if part != "value" and (size is None or variation):
            for low in (constant, linear) if size is None else (constant,):
                b[(..., *low)] = 0.0
                rest = np.max(b, axis=grid)
                scale = np.where((part == "variation") | (rest > OFFSET_ROUNDING * _EPS * whole), rest, scale)
        scale = scale.reshape(scale.shape + (1,) * (a.ndim - rank))
        if size is None:
            return a + (1 if part == "value" else EXACT_DATA) * _EPS * scale * rng.uniform(-1.0, 1.0, a.shape)
        for s in shapes:
            a = a + size * scale * rng.uniform(-1.0, 1.0, scale.shape) * s
        return a
    return noise
