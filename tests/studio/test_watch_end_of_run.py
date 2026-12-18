"""V4: the state at the end of every ``sim.run()`` of a watched simulation is stored, with
the watch left open (a notebook, or two runs in a row).

0.3 stored the final sample at ``unwatch()`` only. With the watch open, the page showed the
final t beside a statistic of an earlier time (the throttles skip the last steps). Oracle: the
simulation's own state read after each run (max of the grid, time, iteration)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

import conatus as cn
from test_studio_v03s import film, heat, records


def _until(cond, timeout: float = 20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        got = cond()
        if got:
            return got
        time.sleep(0.05)
    return cond()


def _stat_at(spool: Path, rid: str, t: float) -> dict | None:
    try:
        rows = [r for r in records(spool, rid) if r["kind"] == "scalars" and "max T" in r]
    except (OSError, json.JSONDecodeError):
        return None
    return next((r for r in reversed(rows) if r["t"] == pytest.approx(t, abs=1e-12)), None)


def test_each_run_stores_its_final_state_with_the_watch_open(tmp_path):
    sim = heat()
    sim.watch("v4open", film={"T": cn.view("T", scale="smoke")},
              stats={"max T": lambda s: float(np.max(s.grid("T")))},
              poll=1, every_s=30.0, scalars_every_s=30.0, controls_every_s=1e-6, spool=tmp_path)
    try:
        for steps in (40, 25):
            sim.run(steps=steps)
            t, it, truth = float(sim.t), int(sim.iteration), float(np.max(sim.grid("T")))
            row = _until(lambda: _stat_at(tmp_path, "v4open", t))
            assert row is not None, f"no statistic stored at the final t = {t}"
            assert row["iteration"] == it and row["max T"] == pytest.approx(truth, rel=1e-14)
            frames = _until(lambda: [r for r in film(tmp_path, "v4open")
                                     if r.get("name") == "T" and r["iteration"] == it])
            assert frames and frames[-1]["t"] == pytest.approx(t)
    finally:
        sim.unwatch()
    rec = records(tmp_path, "v4open")
    its = [r["iteration"] for r in rec if r["kind"] == "scalars" and "max T" in r]
    assert len(its) == len(set(its))                    # close adds no second sample of 65


def test_a_stop_from_the_studio_stores_the_state_where_the_run_ended(tmp_path):
    from test_studio_v03s import control
    sim = heat()
    sim.watch("v4stop", stats={"max T": lambda s: float(np.max(s.grid("T")))},
              poll=1, every_s=30.0, scalars_every_s=30.0, controls_every_s=1e-6, spool=tmp_path)
    try:
        sim.run(steps=3)
        control(tmp_path, "v4stop", "stop", 1)
        sim.run(steps=500, on_stop="return")
        assert sim.stopped and sim.iteration < 503
        t, truth = float(sim.t), float(np.max(sim.grid("T")))
        row = _until(lambda: _stat_at(tmp_path, "v4stop", t))
        assert row is not None and row["max T"] == pytest.approx(truth, rel=1e-14)
    finally:
        sim.unwatch()
