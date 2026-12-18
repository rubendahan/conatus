"""Rows and verdict of one validation check (shared by the check_*.py scripts).

A row compares a measured number with a tolerance written in the script. A row marked ``known``
documents a limitation the changelog already states: it is printed with what was measured and
never changes the verdict. The last line of a check is

    RESULT <name>: <n> passed, <n> failed, <n> known limitation(s) reproduced

and the script exits 1 when a row failed.
"""
from __future__ import annotations

import sys


class Report:
    def __init__(self, name: str, title: str) -> None:
        self.name, self.passed, self.failed, self.known = name, 0, 0, 0
        print(f"{name}: {title}")

    def section(self, text: str) -> None:
        print(f"\n{text}")
        print(f"  {'check':58s} {'measured':>10s} {'tolerance':>10s}  status")

    def row(self, label: str, measured: float, tol: float, *, known: str = "") -> bool:
        ok = bool(measured <= tol)                    # a NaN fails
        if known:
            status = f"KNOWN LIMITATION, reproduced ({known})" if not ok else f"limitation not reproduced here ({known})"
            self.known += not ok
        else:
            status = "PASS" if ok else "FAIL"
            self.passed += ok
            self.failed += not ok
        print(f"  {label:58s} {measured:10.1e} {tol:10.0e}  {status}", flush=True)
        return ok

    def info(self, text: str) -> None:
        print(f"  {text}", flush=True)

    def finish(self) -> int:
        print(f"\nRESULT {self.name}: {self.passed} passed, {self.failed} failed, "
              f"{self.known} known limitation(s) reproduced")
        return 1 if self.failed else 0


def main(run) -> None:
    """Run ``run()`` (which returns the exit status) as a script."""
    sys.exit(run())
