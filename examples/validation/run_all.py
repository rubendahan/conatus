#!/usr/bin/env python3
"""Run the validation checks of this directory and print the summary table.

    python examples/validation/run_all.py [--record] [--summary FILE] [--copy DIR] [--timeout S] [name ...]

Each ``check_<name>.py`` runs in its own interpreter, in a fresh empty directory. Its last line is
``RESULT <name>: <n> passed, <n> failed, <n> known limitation(s) reproduced`` and it exits 1 when a
row failed. The runner keeps that verdict only when the exit status agrees with the line; a crash,
a timeout or a missing result line counts as a failure.

``--record`` writes what each check printed to ``outputs/<name>.txt``, after one header line: the
SHA-256 of the sources the check ran (the script, models.py, oracles.py, _report.py), the versions
of Conatus, Python, NumPy and SciPy, the date, the wall time, the CPU and the thread count.
``--summary FILE`` appends the table and the full outputs in Markdown (the continuous integration
passes the job summary file). ``--copy DIR`` writes what each check printed to ``DIR/<name>.txt``
without touching the recorded outputs. Exit status: 0 when no check failed, 1 otherwise.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = ("models.py", "oracles.py", "_report.py")
RESULT = re.compile(r"^RESULT (\w+): (\d+) passed, (\d+) failed, (\d+) known limitation\(s\) reproduced$")


def sources_sha256(name: str) -> str:
    """SHA-256 of the files a check runs, in a fixed order."""
    h = hashlib.sha256()
    for f in (f"check_{name}.py", *SHARED):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()


def versions() -> str:
    probe = ("import conatus, numpy, scipy, platform; print('conatus', conatus.__version__, '| python', "
             "platform.python_version(), '| numpy', numpy.__version__, '| scipy', scipy.__version__)")
    p = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd="/")
    if p.returncode:
        sys.exit(f"run_all: cannot import conatus:\n{p.stderr[-2000:]}")
    return p.stdout.strip()


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def run_one(name: str, timeout: float) -> tuple[str, tuple[int, int, int], float, str, str]:
    """(verdict, (passed, failed, known), wall seconds, stdout, stderr) of one check."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"cn_validation_{name}_") as work:
        try:
            p = subprocess.run([sys.executable, str(HERE / f"check_{name}.py")], capture_output=True,
                               text=True, timeout=timeout, cwd=work)
            out, err, code = p.stdout, p.stderr, p.returncode
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err, code = f"TIMEOUT after {timeout:g} s", None
    wall = time.perf_counter() - t0
    lines = [ln for ln in out.strip().splitlines() if ln.strip()]
    m = RESULT.match(lines[-1]) if lines else None
    if code is None or m is None or m.group(1) != name:
        return "FAIL", (0, 1, 0), wall, out, err + f"\n(no result line; exit status {code})"
    counts = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    if (code == 0) != (counts[1] == 0) or code not in (0, 1):
        return "FAIL", counts, wall, out, err + f"\n(exit status {code} does not match the result line)"
    return ("PASS" if counts[1] == 0 else "FAIL"), counts, wall, out, err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("only", nargs="*", help="names of the checks to run (default: all)")
    ap.add_argument("--record", action="store_true", help="write outputs/<name>.txt")
    ap.add_argument("--summary", type=Path, help="append a Markdown summary to this file")
    ap.add_argument("--copy", type=Path, help="write the output of each check to this directory")
    ap.add_argument("--timeout", type=float, default=1800.0)
    a = ap.parse_args()
    names = sorted(p.stem[6:] for p in HERE.glob("check_*.py"))
    unknown = sorted(set(a.only) - set(names))
    if unknown:                                   # a typo must not give an empty, passing run
        print(f"run_all: no check named {unknown}; the checks are {names}", file=sys.stderr)
        return 2
    names = [n for n in names if not a.only or n in a.only]
    ver = versions()
    threads = os.environ.get("OMP_NUM_THREADS", "not set")
    print(f"{ver} | {cpu_model()} | OMP_NUM_THREADS {threads}")
    rows, md = [], []
    for name in names:
        verdict, counts, wall, out, err = run_one(name, a.timeout)
        rows.append((name, verdict, counts, wall))
        print(f"{name:12s} {verdict:4s}  {counts[0]:3d} passed  {counts[1]:2d} failed  {counts[2]:2d} known  {wall:6.1f} s",
              flush=True)
        if verdict == "FAIL":
            print(out[-6000:])
            print(err[-4000:], file=sys.stderr)
        if a.record:
            header = (f"# check_{name}.py | sources sha256 {sources_sha256(name)} | {ver} | "
                      f"{datetime.datetime.now(datetime.UTC).date().isoformat()} | {wall:.0f} s | {cpu_model()} | "
                      f"OMP_NUM_THREADS {threads}\n")
            (HERE / "outputs").mkdir(exist_ok=True)
            (HERE / "outputs" / f"{name}.txt").write_text(header + out)
        if a.copy:
            a.copy.mkdir(parents=True, exist_ok=True)
            (a.copy / f"{name}.txt").write_text(out + (f"\n--- standard error ---\n{err}" if err.strip() else ""))
        md.append(f"<details><summary>{name}: {verdict}</summary>\n\n```text\n{out.rstrip()}\n```\n\n</details>\n")
    failed = [r[0] for r in rows if r[1] == "FAIL"]
    print(f"== {len(rows)} checks: {len(rows) - len(failed)} PASS, {len(failed)} FAIL"
          + (f" ({', '.join(failed)})" if failed else ""))
    if a.summary:
        table = ["### Independent validation checks", "", f"`{ver}`", "",
                 "| Check | Verdict | Rows passed | Rows failed | Known limitations reproduced | Time |",
                 "|---|---|---|---|---|---|"]
        table += [f"| `check_{n}.py` | {v} | {c[0]} | {c[1]} | {c[2]} | {w:.0f} s |" for n, v, c, w in rows]
        with open(a.summary, "a") as f:
            f.write("\n".join(table) + "\n\n" + "\n".join(md) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
