"""F978 (security audit of 0.5.0, N1): text of a Dedalus script never becomes code in to_script.

A namespace key holding a line break was written into a comment of the generated program, so the
text after it ran as code when the program ran. Contract: every comment is escaped and the
program has only its template's statements. Oracle: Python's own parser; the program is run and
must leave no marker file.
"""
import ast
import os
import subprocess
import sys
import warnings

from _acceptance import check, is_refusal, passed, start

start(978, "to_script: line breaks in script text stay inside comments")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
SRC = """import numpy as np
import dedalus.public as d3
xc = d3.Coordinate('x')
dist = d3.Distributor(xc, dtype=np.float64)
xb = d3.RealFourier(xc, size=8, bounds=(0, 2*np.pi), dealias=1)
u = dist.Field(name={fname}, bases=xb)
f = dist.Field(name='f', bases=xb)
x = dist.local_grid(xb)
f['g'] = np.sin(x)
problem = d3.LBVP([u], namespace={{{key}: u, 'u': u, 'f': f}})
problem.add_equation({eq})
{extra}
solver = problem.build_solver()
solver.solve()
"""
n = 0
for sep in ("\n", "\r", "\r\n", " ", "\x85", "\x0c"):
    for where in ("key", "fname", "eq", "extra"):
        mark = os.path.abspath(f"MARK_{n}")
        pay = f"{sep}__import__('pathlib').Path({mark!r}).touch(){sep}#"
        kw = {"key": "'v'", "fname": "'u'", "eq": "'u = f'", "extra": ""}
        kw[where] = {"key": repr("v" + pay), "fname": repr("u" + pay),
                     "eq": repr("u = f" + pay), "extra": f"np.frobnicate({('t' + pay)!r})"}[where]
        try:
            prog = cn.from_dedalus(SRC.format(**kw)).to_script()
        except Exception as e:  # noqa: BLE001
            check(is_refusal(e), f"{where} {sep!r}: crash {type(e).__name__}: {e}")
            continue
        code = [s for s in ast.parse(prog).body if not (isinstance(s, ast.Assign) and
                getattr(s.targets[0], "id", "") == "SOURCE")]
        check("pathlib" not in "".join(ast.unparse(s) for s in code),
              f"{where} {sep!r}: payload outside SOURCE")
        n += 1
        if sep in ("\n", "\r", "\r\n") and where == "key":     # the audit's reproducer, run
            with open(f"prog_{n}.py", "w") as fh:
                fh.write(prog)
            subprocess.run([sys.executable, f"prog_{n}.py"], capture_output=True, timeout=250)
            check(not os.path.exists(mark), f"{where} {sep!r}: the marker was created")
passed(f"{n} generated programs hold only their template's statements")
