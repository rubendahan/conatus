"""F981 (hunt 6C, C16): time_average trusted intervals of intermittent series covered 79-88 %.
Oracle: closed-form means. Bursts x = z |e| (z a two-state Markov chain on a fraction p of the time,
mean burst length L; e standard normal): E x = p sqrt(2/pi). White noise: mean 0 (control).
Expected over 500 series: coverage of mean +- 2 se at least 90 % among the trusted bursts series,
and at least 97 % of the white series trusted."""
from _acceptance import check, passed, start

start(981, "time_average on intermittent series: flagged or covered")
import math  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402


def markov01(rng, n, p01, p10):
    out = np.empty(n)
    i, cur = 0, int(rng.random() < p01 / (p01 + p10))
    while i < n:
        L = rng.geometric(p10 if cur else p01)
        out[i:i + L] = cur
        i += L
        cur = 1 - cur
    return out


def run(gen, mean, seed, trials=500):
    rng = np.random.default_rng(seed)
    tr = cov = 0
    for _ in range(trials):
        r = cn.time_average(gen(rng), discard=0)
        if r.trusted:
            tr += 1
            lo, hi = r.interval
            cov += lo <= mean <= hi
    return tr, cov / max(tr, 1)


out = []
for p, L in ((0.02, 50), (0.01, 100)):
    p10 = 1.0 / L
    tr, cov = run(lambda r, p=p, p10=p10: markov01(r, 20000, p10 * p / (1 - p), p10)
                  * np.abs(r.standard_normal(20000)),
                  p * math.sqrt(2 / math.pi), seed=int(1 / p))
    check(tr == 0 or cov >= 0.90, f"bursts p={p} L={L}: {tr}/500 trusted, coverage {cov:.3f}")
    out.append(f"bursts {p}: {tr}/500 trusted, {cov:.3f}")
tw, cw = run(lambda r: r.standard_normal(4000), 0.0, seed=3)
check(tw >= 485 and 0.92 <= cw <= 0.99, f"white control: {tw}/500 trusted, coverage {cw:.3f}")
passed("; ".join(out) + f"; white {tw}/500, {cw:.3f}")
