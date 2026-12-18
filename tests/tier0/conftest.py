"""Tier-0 validation suite (pyramid D0.2-D0.4, D0.6). About 410 tests, ~8 CPU-minutes: every test is
marked slow, so the fast suite skips them; run with ``-m slow tests/tier0`` in a Slurm job."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))


def pytest_collection_modifyitems(config, items):
    here = os.path.dirname(__file__)
    for item in items:
        if str(item.fspath).startswith(here):
            item.add_marker(pytest.mark.slow)
