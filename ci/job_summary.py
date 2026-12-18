#!/usr/bin/env python3
"""Markdown summaries for the continuous integration (GitHub Actions job summary).

    python ci/job_summary.py versions                  what runs: Conatus, its core, Python, NumPy, SciPy
    python ci/job_summary.py tests <junit.xml>         counts of the test suite, failures, skips
    python ci/job_summary.py acceptance <directory>    the results.tsv files of acceptance/findings/run_all.py

Each prints to standard output; the workflow appends it to the job summary. The exit status is 0
when the input could be read: the verdict of a job is the exit status of the step that ran the
tests, never of this script. Standard library only (``versions`` imports the packages it reports).
"""
from __future__ import annotations

import platform
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

MAX_ROWS = 40          # failures or skips listed in full; the artifact of the job has every line


def _cell(text: str, width: int = 240) -> str:
    """One table cell: a single line, bars escaped."""
    line = " ".join(str(text).split())
    line = (line[:width] + " ...") if len(line) > width else line
    return line.replace("|", "\\|")


def versions() -> int:
    import numpy
    import scipy

    import conatus
    import conatus.runtime as runtime
    cpu = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    print("### What ran\n")
    print(f"- Conatus {conatus.__version__}, compiled core: {runtime.CORE_SOURCE}")
    print(f"- Python {platform.python_version()}, NumPy {numpy.__version__}, SciPy {scipy.__version__}")
    print(f"- {platform.system()} {platform.machine()}, {cpu}\n")
    return 0


def tests(report: str) -> int:
    path = Path(report)
    print("### Fast test suite\n")
    if not path.is_file():
        print(f"No test report at `{report}`: the test suite did not start or did not finish.\n")
        return 0
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    total = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    seconds = sum(float(s.get("time", 0.0)) for s in suites)
    passed = total["tests"] - total["failures"] - total["errors"] - total["skipped"]
    print("`pytest -m \"not slow and not gpu\"`\n")
    print("| Passed | Failed | Errors | Skipped | Time |\n|---|---|---|---|---|")
    print(f"| {passed} | {total['failures']} | {total['errors']} | {total['skipped']} | {seconds:.0f} s |\n")
    bad, skipped = [], []
    for case in root.iter("testcase"):
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        for kind in ("failure", "error"):
            node = case.find(kind)
            if node is not None:
                bad.append((name, kind, node.get("message") or ""))
        node = case.find("skipped")
        if node is not None:
            skipped.append((name, node.get("message") or ""))
    if bad:
        print("| Failed test | Kind | Message |\n|---|---|---|")
        for name, kind, message in bad[:MAX_ROWS]:
            print(f"| `{_cell(name)}` | {kind} | {_cell(message)} |")
        if len(bad) > MAX_ROWS:
            print(f"\n{len(bad) - MAX_ROWS} more in the test report of the job's artifact.")
        print()
    if skipped:
        print("| Skipped test | Reason |\n|---|---|")
        for name, message in skipped[:MAX_ROWS]:
            print(f"| `{_cell(name)}` | {_cell(message)} |")
        if len(skipped) > MAX_ROWS:
            print(f"\n{len(skipped) - MAX_ROWS} more in the test report of the job's artifact.")
        print()
    return 0


def acceptance(directory: str) -> int:
    print("### Acceptance scripts (acceptance/findings/, against the installed package)\n")
    rows, header = [], ""
    for tsv in sorted(Path(directory).glob("**/results.tsv")):
        for line in tsv.read_text().splitlines():
            if line.startswith("#"):
                header = header or line.lstrip("# ")
            elif line and not line.startswith("finding\t"):
                rows.append(line.split("\t"))
    if not rows:
        print(f"No results under `{directory}`: the scripts did not start or did not finish.\n")
        return 0
    count = {k: sum(r[1] == k for r in rows) for k in ("PASS", "FAIL", "SKIP")}
    wall = sum(float(r[2]) for r in rows)
    print(f"`{_cell(header.split(' host ')[0])}`\n")
    print("| Scripts | PASS | FAIL | SKIP | Time, summed |\n|---|---|---|---|---|")
    print(f"| {len(rows)} | {count['PASS']} | {count['FAIL']} | {count['SKIP']} | {wall:.0f} s |\n")
    for word, title in (("FAIL", "Failed"), ("SKIP", "Skipped (the script says why)")):
        chosen = [r for r in rows if r[1] == word]
        if chosen:
            print(f"| {title} | Name | Detail |\n|---|---|---|")
            for r in sorted(chosen)[:MAX_ROWS]:
                print(f"| {r[0]} | {_cell(r[4])} | {_cell(r[5] if len(r) > 5 else '')} |")
            if len(chosen) > MAX_ROWS:
                print(f"\n{len(chosen) - MAX_ROWS} more in the job's artifact.")
            print()
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["versions"] and len(argv) == 1:
        return versions()
    if argv[:1] == ["tests"] and len(argv) == 2:
        return tests(argv[1])
    if argv[:1] == ["acceptance"] and len(argv) == 2:
        return acceptance(argv[1])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
