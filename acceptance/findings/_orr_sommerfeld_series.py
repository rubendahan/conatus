"""Orr-Sommerfeld eigenvalues of plane Poiseuille flow from a power series in y: the references of F1160.

    (D^2 - a^2)^2 v = i a Re [(1 - y^2 - c)(D^2 - a^2) v + 2 v],   v(+-1) = v'(+-1) = 0.

The solutions are entire functions; the even and the odd ones are summed apart with 90 digits, and the 2 x 2 determinant of
the wall conditions is solved for c. No matrix, no collocation, no import of Conatus. Needs mpmath:

    python _orr_sommerfeld_series.py            recomputes the constants and compares them with REFERENCES
"""

# (Re, alpha, parity) -> c
REFERENCES = {
    (1e4, 1.8, "even"): 0.95252684556726 - 0.04671478485331j,
    (1e4, 1.8, "odd"): 0.95259014202129 - 0.04682962156414j,
    (1e4, 1.8, "odd, second branch"): 0.97365960391160 - 0.02608695516606j,
    (1e4, 1.0, "even"): 0.23752648882047 + 0.00373967062298j,
    (5772.0, 1.02, "even"): 0.26393810937459 - 0.00000042169193j,
}


def eigenvalue(Re, alpha, odd, near, digits=90, terms=900):
    """The eigenvalue c of that parity found from ``near`` (Muller iteration)."""
    import mpmath as mp
    mp.mp.dps = digits
    a2, R = mp.mpf(alpha) ** 2, 1j * mp.mpf(alpha) * mp.mpf(Re)

    def determinant(c):
        walls = []
        for lead in ((1, 0), (0, 1)):
            a = [mp.mpc(0)] * (terms + 6)
            a[odd], a[2 + odd] = map(mp.mpc, lead)
            before = mp.mpc(0)                          # coefficient n - 2 of (D^2 - a^2) v
            for n in range(odd, terms, 2):
                second = (n + 2) * (n + 1) * a[n + 2]
                here = second - a2 * a[n]
                a[n + 4] = (2 * a2 * second - a2 * a2 * a[n] + R * ((1 - c) * here - before + 2 * a[n])) / (
                    (n + 4) * (n + 3) * (n + 2) * (n + 1))
                before = here
            walls.append((mp.fsum(a), mp.fsum(n * x for n, x in enumerate(a))))
        return walls[0][0] * walls[1][1] - walls[0][1] * walls[1][0]

    c = mp.mpc(near)
    step = mp.mpf(10) ** -7
    return complex(mp.findroot(determinant, (c, c * (1 + step), c * (1 - step)), solver="muller",
                               tol=mp.mpf(10) ** -60, maxsteps=25, verify=False))


if __name__ == "__main__":
    for (Re, alpha, parity), value in REFERENCES.items():
        c = eigenvalue(Re, alpha, int(parity.startswith("odd")), round(value.real, 6) + 1j * round(value.imag, 6))
        print(f"Re {Re:g} alpha {alpha:g} {parity}: {c:.14f}, kept {value:.14f}, difference {abs(c - value):.1e}")
        assert abs(c - value) < 2e-14
