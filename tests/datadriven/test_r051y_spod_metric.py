"""Lot GPT numerical review of 0.5.0, GL10: one-sided SPOD with a complex Gram matrix.

Real data q, Hermitian W with Im W != 0: the energies at +f and -f differ, so doubling one side
does not keep the energy, and onesided=True must be refused. 0.5.0 judged "real" on the Cholesky
factor, globally: an unused entry of scale 1e12 hid the coupling (energy 0.725 for 0.5).

Oracle (independent of Conatus): the time-domain energy (1/nt) sum_t q_t^H W q_t, which is the
integral of the two-sided density (Parseval); here 0.5 exactly.
"""
import itertools

import numpy as np
import pytest

from conatus.datadriven import DataInnerProduct, spod
from conatus.errors import OptionError

Q = np.tile(np.array([[0.0, 0.0, 0.0, 0.0],
                      [1.0, 0.0, 0.0, 0.0],
                      [0.0, 10.0, 0.0, 0.0]]), (1, 4))


def metric(scale, coupling):
    return np.array([[scale ** 2, 0, 0], [0, 1, 1j * coupling], [0, -1j * coupling, 0.01]])


def energy(q, W):
    return float(np.einsum("it,ij,jt->", q.conj(), W, q).real / q.shape[1])


def run(q, W, onesided):
    r = spod(q, dt=1.0, nfft=4, noverlap=0, window="boxcar", mean="keep", onesided=onesided,
             inner_product=DataInnerProduct.gram(W), n_modes=1)
    # all eigenvalues: the total energy of the density, sum over the bins times df = 1/4
    return float(r.eigenvalues.sum() / 4)


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e3, 1e6, 1e9, 1e12])
@pytest.mark.parametrize("perm", list(itertools.permutations(range(3))))
def test_onesided_refuses_a_complex_metric_at_every_scale_and_order(scale, perm):
    p = list(perm)
    W = metric(scale, 0.09)[np.ix_(p, p)]
    q = Q[p]
    assert energy(q, W) == pytest.approx(0.5, rel=1e-14)
    assert not DataInnerProduct.gram(W).is_real
    with pytest.raises(OptionError, match="complex Gram"):
        run(q, W, onesided=True)
    assert run(q, W, onesided=False) == pytest.approx(0.5, rel=1e-12)   # two-sided control


@pytest.mark.parametrize("scale", [1.0, 1e12])
@pytest.mark.parametrize("perm", list(itertools.permutations(range(3))))
def test_onesided_with_a_real_metric_keeps_the_energy(scale, perm):
    p = list(perm)
    W = metric(scale, 0.0)[np.ix_(p, p)].astype(complex)    # complex dtype, zero imaginary part
    q = Q[p]
    assert DataInnerProduct.gram(W).is_real
    assert run(q, W, onesided=True) == pytest.approx(energy(q, W), rel=1e-12)


def test_coupling_is_measured_in_the_units_of_the_diagonal():
    # Im W_12 / sqrt(W_11 W_22) = 0.09 / sqrt(0.01) = 0.9, whatever the unused entry
    for scale in (1.0, 1e12):
        ip = DataInnerProduct.gram(metric(scale, 0.09))
        assert ip.imaginary_coupling == pytest.approx(0.9, rel=1e-14)
    # a unit change of one coupled entry leaves it unchanged
    D = np.diag([1.0, 1e-8, 1e8])
    assert DataInnerProduct.gram(D @ metric(1.0, 0.09) @ D).imaginary_coupling == \
        pytest.approx(0.9, rel=1e-12)


def test_rounding_level_imaginary_part_counts_as_real():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((5, 5))
    W = A @ A.T + 5 * np.eye(5)
    E = 1e-15 * rng.standard_normal((5, 5))
    Wc = W + 1j * (E - E.T) * np.sqrt(np.outer(np.diag(W), np.diag(W))) * 1e-2
    assert DataInnerProduct.gram(Wc).is_real


def test_coupling_without_gram_constructor_is_recomputed():
    ip = DataInnerProduct.gram(metric(1e12, 0.09))
    bare = DataInnerProduct("gram", 3, F=ip.F)
    assert bare.imaginary_coupling == pytest.approx(0.9, rel=1e-6) and not bare.is_real


def test_confidence_states_what_it_covers():
    # the interval is for the Welch expectation of independent blocks, not S(f)
    import importlib
    spod_module = importlib.import_module("conatus.datadriven.spod")

    def flat(text):
        return " ".join(text.split())
    q = np.random.default_rng(0).standard_normal((1, 256))
    r = spod(q, dt=1.0, nfft=16, noverlap=0, window="hann", mean="subtract", onesided=True,
             inner_product=DataInnerProduct.euclidean(1), n_modes=1)
    assert "not of S(f)" in r.explain()
    assert "not an interval for the spectral density S(f)" in flat(spod_module.__doc__)
    assert "not for the spectral density S(f)" in flat(r.confidence.__doc__)
