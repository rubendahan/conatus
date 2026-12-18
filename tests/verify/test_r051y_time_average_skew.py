"""Lot time_average trusted intervals of intermittent series.

Oracle: closed-form means. Bursts: x = z |e| with z a two-state Markov chain (on a fraction p of
the time, mean burst length L) and e standard normal, so E x = p sqrt(2/pi). Before the skewness
flag of the batch means, trusted intervals covered 79 % (p = 1 %, L = 100) and 88 % (p = 2 %,
L = 50); measured with 2000 series per setting.
"""
import math

import numpy as np
import pytest
from scipy import stats

import conatus as cn
from conatus.verify.statistics import BATCH_SKEW_MAX, _skewness


def markov01(rng, n, p01, p10):
    out = np.empty(n)
    i, cur = 0, int(rng.random() < p01 / (p01 + p10))
    while i < n:
        L = rng.geometric(p10 if cur else p01)
        out[i:i + L] = cur
        i += L
        cur = 1 - cur
    return out


def bursts(rng, n, p, L):
    p10 = 1.0 / L
    return markov01(rng, n, p10 * p / (1 - p), p10) * np.abs(rng.standard_normal(n))


def coverage(gen, mean, trials, seed):
    rng = np.random.default_rng(seed)
    tr = cov = 0
    for _ in range(trials):
        r = cn.time_average(gen(rng), discard=0)
        if r.trusted:
            tr += 1
            lo, hi = r.interval
            cov += lo <= mean <= hi
    return tr, cov / max(tr, 1)


def test_skewness_matches_scipy():
    b = np.random.default_rng(0).lognormal(size=20)
    assert _skewness(b) == pytest.approx(stats.skew(b, bias=False), rel=1e-12)
    assert _skewness(np.ones(20)) == 0.0


@pytest.mark.parametrize("p,L", [(0.02, 50), (0.01, 100)])
def test_bursts_are_flagged_or_covered(p, L):
    tr, cov = coverage(lambda r: bursts(r, 20000, p, L), p * math.sqrt(2 / math.pi), 300, 7)
    # 0.5.0: every series trusted, coverage 0.88 and 0.79
    assert tr == 0 or cov >= 0.90, (tr, cov)


def test_gaussian_control_is_rarely_flagged():
    rng = np.random.default_rng(11)
    flagged = sum(not cn.time_average(rng.standard_normal(4000), discard=0).trusted
                  for _ in range(400))
    assert flagged <= 12                              # 0.75 % measured over 2000


def test_flag_and_explain_name_the_skewness():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(4000)
    x[1000:1100] += 40.0                              # one burst: one batch mean far out
    r = cn.time_average(x, discard=0)
    assert abs(r.batch_skewness) > BATCH_SKEW_MAX and not r.trusted
    assert any("skewed" in f for f in r.flags) and "skewness of the batch means" in r.explain()
