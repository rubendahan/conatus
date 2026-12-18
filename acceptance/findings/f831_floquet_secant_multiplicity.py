"""F831 (GP4 of the external review of 0.5.0): the Hill secant on a 65-fold exponent returned an
iterate 1.36e-6 off as converged (the scaled determinant underflowed and the step became exactly
zero), and CertifiedRoot.certify certified it. A = diag(1 x m, -1e8), omega = 1000, Nh = 0 and 1,
start 1.1, tol 1e-12, 2000 iterations. Oracle: the exponents are the given rates. Pass: every
certified or converged root is within 1e-9 of a rate; anything else is refused. Control:
multiplicity 1 converges and certifies.
"""
import numpy as np
from _acceptance import check, passed, start

start(831, "Floquet secant: multiple and clustered exponents are right or refused")
from conatus.floquet import CertifiedRoot, secant_root  # noqa: E402
from conatus.floquet.hill_general import hill_from_blocks  # noqa: E402

cases = {"multiplicity 1": np.r_[1.0, -1e8], "multiplicity 65": np.r_[np.ones(65), -1e8],
         "65 rates within 1e-6": np.r_[1 + np.linspace(-1e-6, 1e-6, 65), -1e8]}
out = []
for name, rates in cases.items():
    study, conv = {}, []
    for nh in (0, 1):
        H = hill_from_blocks(np.eye(len(rates)), -np.diag(rates), {}, Nh=nh, omega=1000.0,
                             label="x'=Ax", note="")
        r = secant_root(H, 1.1, tol=1e-12, max_iterations=2000, allow_unconverged=True)
        study[f"Nh={nh}"] = r.mu
        conv.append(r.converged)
        err = np.min(np.abs(r.mu - rates[:-1]))
        check(not r.converged or err < 1e-9, f"{name}, Nh={nh}: converged with error {err:.2e}")
    D = H.dense(r.mu)
    res = np.linalg.svd(D, compute_uv=False)[-1] / np.linalg.norm(D, "fro")
    c = CertifiedRoot(mu=r.mu, residual=res, iterations=r.iterations, params={"Nh": 1},
                      convergence=study, converged=r.converged)
    c.certify(residual_tol=1e-12, convergence_tol=1e-10)
    err = np.min(np.abs(c.mu - rates[:-1]))
    print(f"{name}: converged {conv}, status {c.status}, error {err:.2e}")
    check(c.status != "certified" or err < 1e-9, f"{name}: certified with error {err:.2e}")
    out.append(f"{name}: {c.status} ({err:.1e})")
    if name == "multiplicity 1":
        check(c.status == "certified" and err < 1e-12, f"control not certified: {c.reasons}")
passed("; ".join(out))
