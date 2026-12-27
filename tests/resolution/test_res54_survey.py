"""The res54 survey as tests: no solve or run that is wrong by more than 1 % may come without a warning.

``res54_survey.py`` holds the cases, drawn and committed before any run, and compares with closed
forms. Here: a short selection on every geometry, and the whole survey (slow). ``KNOWN`` lists the
results that are still wrong without a warning, each a strict xfail. Names are ``seed:case``. The
eigenvalues of the survey carry marks per mode, not one warning: they are not judged here."""
import json
import os
import subprocess
import sys

import pytest

from tests.resolution import res54_survey as survey

CASES = {c[0]: c for c in survey.cases()}
#: seed:case -> why it is wrong by more than survey.WRONG and not warned
KNOWN = {
    "54:box2d/ivp/spike/0/0": "8 points: too few modes for a verdict; explain() alone says not judged",
    "1054:box2d/lbvp/spike/0/1": "a spike narrower than the grid, off the two lines where the data are sampled",
    "1054:sphere/ivp/spike/0/1": "a spike narrower than the grid, off the lines where the data are sampled",
}
#: (seed:case, a warning is wanted). For each geometry, by a rule: the quickest wrong solve and run
#: (above 5 %; first those that 0.5.2 left without a warning) and the quickest right result (below 1e-6).
FAST = (
    ("54:periodic/lbvp/interior/2/0", True),
    ("54:periodic/ivp/spike/0/0", True),
    ("54:periodic/lbvp/smooth/2/0", False),
    ("54:walls/lbvp/interior/2/1", True),
    ("54:walls/start/interior/1/4", True),
    ("54:walls/lbvp/wall/0/1", False),
    ("54:sincos/lbvp/interior/1/0", True),
    ("54:sincos/start/spike/0/0", True),
    ("54:sincos/lbvp/smooth/0/0", False),
    ("54:compound/lbvp/interior/2/0", True),
    ("54:compound/ivp/spike/0/0", True),
    ("54:compound/lbvp/unforced/2/2", False),
    ("54:line/lbvp/interior/0/0", True),
    ("54:line/start/interior/0/1", True),
    ("54:line/lbvp/smooth/2/1", False),
    ("54:half/lbvp/spike/1/0", True),
    ("54:half/ivp/smooth/1/1", True),
    ("54:half/lbvp/wall/0/1", False),
    ("54:map_line/lbvp/interior/1/0", True),
    ("54:map_line/lbvp/spike/3/2", False),
    ("54:map_half/lbvp/interior/2/1", True),
    ("54:map_half/lbvp/wall/0/2", False),
    ("54:box2d/lbvp/interior/0/0", True),
    ("54:box2d/start/spike/0/0", True),
    ("54:box2d/lbvp/smooth/1/0", False),
    ("54:mapped/lbvp/interior/0/3", True),
    ("54:mapped/start/spike/0/3", True),
    ("54:mapped/lbvp/smooth/1/3", False),
    ("54:disk/lbvp/interior/1/0", True),
    ("54:disk/start/spike/0/0", True),
    ("54:disk/ivp/decay/0/0", False),
    ("54:annulus/lbvp/interior/0/0", True),
    ("54:annulus/start/spike/0/0", True),
    ("54:annulus/lbvp/unforced/0/2", False),
    ("54:sphere/lbvp/spike/0/0", True),
    ("54:sphere/start/spike/0/0", True),
    ("54:sphere/lbvp/smooth/0/1", False),
    ("54:pipe/lbvp/unforced/0/0", True),
    ("54:pipe/start/interior/0/0", True),
    ("54:pipe/lbvp/smooth/1/2", False),
    ("54:ball/lbvp/interior/1/0", True),
    ("54:ball/ivp/interior/0/0", True),
    ("54:ball/lbvp/unforced/0/1", False),
    ("54:shell/lbvp/unforced/0/0", True),
    ("54:shell/start/interior/0/0", True),
    ("54:shell/lbvp/unforced/1/2", False),
)


def unwarned(rows):
    """[(case, N, unknown, error)] of the solves and runs wrong by more than survey.WRONG without a warning."""
    return [(r["case"], r["N"], u, e) for r, u, e, how in survey.verdicts(rows)
            if e > survey.WRONG and how != "warned" and r["problem"] != "evp"]


def _row(name, monkeypatch):
    seed, case = name.split(":")
    monkeypatch.setattr(survey, "SEED", int(seed))
    row = survey.run_case(*CASES[case])
    if "err" not in row:
        raise RuntimeError(f"the case did not run: {row}")       # not an AssertionError: never an xfail
    return row


@pytest.mark.parametrize("name, wanted", FAST, ids=[c for c, _ in FAST])
def test_a_wrong_result_is_warned_and_a_right_one_is_not(name, wanted, monkeypatch):
    row = _row(name, monkeypatch)
    errors = [e for _r, _u, e, _how in survey.verdicts([row])]
    assert max(errors) > survey.WRONG if wanted else max(errors) < survey.RIGHT
    assert bool(row["warned"]) == wanted, row["warned"]


@pytest.mark.parametrize("name", [
    pytest.param(c, id=c, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=why))
    for c, why in KNOWN.items()])
def test_a_known_wrong_result_is_warned(name, monkeypatch):
    assert not unwarned([_row(name, monkeypatch)])


@pytest.mark.slow
@pytest.mark.parametrize("seed", [54, 1054])
def test_the_whole_survey_has_no_other_unwarned_error(seed, tmp_path):
    n = max(1, min(12, len(os.sched_getaffinity(0))))
    env = {**os.environ, "RES54_SEED": str(seed), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    outs = [tmp_path / f"{k}.jsonl" for k in range(n)]
    jobs = [subprocess.Popen([sys.executable, survey.__file__, "run", str(k), str(n), "3000", str(outs[k])], env=env)
            for k in range(n)]
    assert [j.wait() for j in jobs] == [0] * n
    rows = [json.loads(s) for o in outs for s in o.read_text().splitlines()]
    assert len(rows) == len(CASES)
    assert {f"{seed}:{c}" for c, *_ in unwarned(rows)} == {c for c in KNOWN if c.startswith(f"{seed}:")}
