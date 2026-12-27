"""Energy limits: below them the energy of every disturbance decays, whatever its size.

Largest ratio of production to dissipation over the fields that satisfy the conditions, by a Galerkin
method in polynomials with exact integrals. Nothing of the library is used. Lengths in half gaps."""
import numpy as np
import scipy.linalg as sl
from numpy.polynomial import Legendre
from scipy.optimize import minimize_scalar

N = 24
Z, W = np.polynomial.legendre.leggauss(3 * N)
WALL = Legendre([2 / 3, 0, -2 / 3])                              # 1 - z^2
ONCE = [WALL * Legendre.basis(j) for j in range(N)]              # zero at the walls
TWICE = [WALL * f for f in ONCE]                                 # and their slope
F, F1 = (np.array([f.deriv(d)(Z) if d else f(Z) for f in ONCE]) for d in (0, 1))
V, V1, V2 = (np.array([f.deriv(d)(Z) if d else f(Z) for f in TWICE]) for d in (0, 1, 2))


def product(a, b, weight=1.0):
    return (a * W * weight) @ b.T


def loss_scalar(k):
    return product(F1, F1) + k * k * product(F, F)


def loss_flow(k):
    """Dissipation of (v, w) or (u, w) free of divergence, by the component w normal to the walls."""
    return product(V2, V2) / k**2 + 2 * product(V1, V1) + k * k * product(V, V)


def ratio(production, loss):
    return 1 / sl.eigh(production, loss, eigvals_only=True)[-1]


def smallest(f):
    return float(minimize_scalar(f, bounds=(1.0, 3.5), method="bounded", options={"xatol": 1e-7}).fun)


def pair(k, weight):
    """A scalar (temperature or streamwise velocity) and rolls that exchange energy by weight(z)."""
    P = product(F, V, weight)
    return ratio(np.block([[0 * P, P], [P.T, 0 * P]]), sl.block_diag(loss_scalar(k), loss_flow(k)))


def waves(k):
    """Disturbances that depend on the streamwise direction and on z: u = i w'/k."""
    K = 2j / k * product(V, V1, Z)
    return ratio((K + K.conj().T) / 2, loss_flow(k).astype(complex))


def poiseuille():
    """Re = (velocity at the centre) (half gap)/(viscosity), U = 1 - z^2. Smallest value for disturbances
    without streamwise variation, and for those without spanwise variation."""
    return smallest(lambda k: pair(k, Z)), smallest(waves)


def rayleigh():
    """Ra on the whole gap, rigid walls at fixed temperatures: 16 times that on the half gap, whose square
    root multiplies the exchange 2 <w T> once the two equations are made symmetric."""
    return 16 * smallest(lambda k: pair(k, 1.0))**2
