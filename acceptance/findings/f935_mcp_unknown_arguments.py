"""F935 (MCP arguments): an MCP tool refuses an unknown, missing or mistyped argument.

Before 0.5.1 the SDK's argument model ignored unknown names, so ``list_records(nme="heat_a")``
returned every record as if filtered. Oracle: the tool's own signature (inspect), and the
registry written here: two records, one named heat_a. The misspelt call is refused (CN151, the
known names listed), a string for an int is refused (CN180), and the right call returns one record.
"""
import inspect
import json
import os

from _acceptance import check, passed, start

start(935, "MCP tools refuse unknown or mistyped arguments")
os.environ["CN_RUNS"] = os.path.abspath("runs")
import conatus as cn  # noqa: E402
from conatus import agent_mcp as M  # noqa: E402
from conatus.studio.client import SpoolClient  # noqa: E402

cn.runs.record(name="heat_a", params={"kappa": 0.2})
cn.runs.record(name="heat_b", params={"kappa": 0.4})
tools = M.ConatusTools(SpoolClient(os.path.abspath("spool")), (), registry=os.environ["CN_RUNS"])
fn = tools.tools()["list_records"][0]
known = list(inspect.signature(fn).parameters)
try:
    tools.call("list_records", {"nme": "heat_a"})
    check(False, "list_records(nme=...) ran")
except M.Refusal as err:
    body = err.body() if hasattr(err, "body") else {}
    text = json.dumps(body) + str(err)
    check("CN151" in text and "'name'" in text, f"unknown name refused without CN151 and the fix: {text[:300]}")
    check(all(k in text for k in known), f"refusal does not list the known names {known}")
try:
    tools.call("list_records", {"limit": "5"})
    check(False, "list_records(limit='5') ran")
except M.Refusal as err:
    check("CN180" in json.dumps(err.body() if hasattr(err, "body") else {}) + str(err), "a string for an int is not CN180")
got = json.loads(tools.call("list_records", {"name": "heat_a"}))["untrusted_data"]["records"]
check(len(got) == 1, f"control: name='heat_a' returned {len(got)} records, want 1")
passed("unknown and mistyped arguments refused; the right call returns the one record")
