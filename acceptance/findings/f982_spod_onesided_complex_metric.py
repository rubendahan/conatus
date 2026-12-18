"""F982 (GPT numerical review of 0.5.0, GL10): one-sided SPOD accepted a complex Gram matrix when an
unused entry had a large scale (energy 0.725 for 0.5).
Oracle: the time-domain energy (1/nt) sum_t q_t^H W q_t = 0.5, computed directly (Parseval)."""
from _acceptance import check, passed, refused, start

start(982, "one-sided SPOD and a complex metric, every scale and order")
import itertools  # noqa: E402

import numpy as np  # noqa: E402

from conatus.datadriven import DataInnerProduct, spod  # noqa: E402

q0 = np.tile(np.array([[0., 0., 0., 0.], [1., 0., 0., 0.], [0., 10., 0., 0.]]), (1, 4))
n = 0
for scale, coupling in itertools.product((1., 1e3, 1e6, 1e9, 1e12), (0.09, 0.0)):
    W0 = np.array([[scale ** 2, 0, 0], [0, 1, 1j * coupling], [0, -1j * coupling, .01]])
    for p in map(list, itertools.permutations(range(3))):
        W, q = W0[np.ix_(p, p)], q0[p]
        ref = np.einsum("it,ij,jt->", q.conj(), W, q).real / q.shape[1]
        check(abs(ref - 0.5) < 1e-14, f"reference {ref}")
        kw = dict(dt=1., nfft=4, noverlap=0, window="boxcar", mean="keep", n_modes=1,
                  inner_product=DataInnerProduct.gram(W))
        two = spod(q, onesided=False, **kw).eigenvalues.sum() / 4
        check(abs(two - ref) < 1e-12, f"two-sided control {two} at scale {scale}, order {p}")
        ok, r = refused(spod, q, onesided=True, **kw)
        if coupling:
            check(ok, f"scale {scale}, order {p}: complex metric accepted one-sided, energy "
                      f"{r.eigenvalues.sum() / 4 if not ok else ''} for {ref}")
        else:
            check(not ok and abs(r.eigenvalues.sum() / 4 - ref) < 1e-12,
                  f"real metric control refused or wrong at scale {scale}, order {p}")
        n += 1
passed(f"{n} cases: complex metrics refused one-sided, energies 0.5 otherwise")
