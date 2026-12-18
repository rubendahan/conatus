"""Maturity of the public features (``docs/site/feature_status.toml``), and the changelog digest
of the page ``limitations`` (known limitations, wrong results fixed).

As a Sphinx extension it adds, at build time, a status line under the title of every guide page
that the file names, and the table of the page ``guide/status`` (in place of the line
``<!-- feature-status-table -->``). ``gen_llms.py`` imports :func:`llms_lines` for ``llms.txt``.
Standard library only.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
SOURCE = SITE / "feature_status.toml"
LEVELS = ("stable", "beta", "experimental")
PLACEHOLDER = "<!-- feature-status-table -->"
LABEL = {"stable": "Stable", "beta": "Beta", "experimental": "Experimental"}


def load(path: Path = SOURCE) -> dict:
    """The parsed file: ``checked`` and the list ``feature``."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def by_page(data: dict) -> dict[str, list[dict]]:
    """Page (``guide/x``) -> the features it documents, in file order."""
    out: dict[str, list[dict]] = {}
    for feat in data["feature"]:
        for page in feat["pages"]:
            out.setdefault(page, []).append(feat)
    return out


def banner(feats: list[dict], status_link: str) -> str:
    """The MyST block placed under the title of a guide page."""
    items = "; ".join(f"{f['name']}: **{LABEL[f['level']]}**" for f in feats)
    word = "Status" if len(feats) == 1 else "Status of the features on this page"
    extra = ""
    if any(f["level"] == "experimental" for f in feats):
        extra = " Experimental features may change in a minor release without a deprecation."
    return (f"\n:::{{admonition}} {word}\n:class: feature-status\n\n{items}.{extra} "
            f"What each level means, and why each feature has its level: {{doc}}`{status_link}`.\n:::\n\n")


def table(data: dict) -> str:
    """The Markdown table of the status page, grouped by level."""
    rows = ["| Feature | Level | Evidence | Why | Pages |", "|---|---|---|---|---|"]
    for level in LEVELS:
        for f in (f for f in data["feature"] if f["level"] == level):
            pages = ", ".join(f"{{doc}}`/{p}`" for p in f["pages"])
            rows.append(f"| {f['name']} | {LABEL[level]} | {', '.join(f['evidence'])} | {f['why']} | {pages} |")
    return "\n".join(rows) + "\n"


def llms_lines(data: dict | None = None) -> list[str]:
    """The section of ``llms.txt``: one line per level."""
    data = data or load()
    out = [f"Status of features (checked {data['checked']}; stable, beta, experimental; "
           "docs/guide/status.html says why):", ""]
    for level in LEVELS:
        names = [f["name"] for f in data["feature"] if f["level"] == level]
        out.append(f"- {LABEL[level]}: " + "; ".join(names) + ".")
    return out


_TITLE = re.compile(r"^# .*\n", re.M)

# ---- the changelog digest of guide/limitations ---------------------------------------------------
CHANGELOG = SITE.parent.parent / "CHANGELOG.md"
LIMITS_PLACEHOLDER = "<!-- known-limitations -->"
SILENT_PLACEHOLDER = "<!-- silent-fixes -->"
_FIX_SECTION = re.compile(r"^(?:Fixed|Correctness|Behaviour changes|Changed: results that can differ)", re.I)
# a fixed entry that describes a wrong result given without an error: the words the changelog uses
SILENT_WORDS = re.compile(r"\bwrong\b(?! (?:length|type|shape|kind|size|keyword|argument|dtype))|\bsilent(?:ly)?\b|without (?:a |any )?(?:warning|word|error)|"
                          r"\bincorrect\b|\bspurious\b|\bmissed\b|\b(?:was|were) lost\b|\bgave\b|\bnot detected\b|\b(?:was|were|is|are) dropped\b|\bdropped (?:the|without)\b",
                          re.I)


def changelog_sections(path: Path = CHANGELOG) -> list[tuple[str, str, list[str]]]:
    """(version, section heading, bullet texts) of every ``###`` section of the changelog."""
    out, version, head, items = [], "", None, []

    def flush():
        if head is not None:
            out.append((version, head, [i.strip() for i in items]))
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            flush()
            m = re.match(r"## \[([^\]]+)\]", line)
            version, head, items = (m.group(1) if m else line[3:]), None, []
        elif line.startswith("### "):
            flush()
            head, items = line[4:].strip(), []
        elif head is not None and line.startswith("- "):
            items.append(line[2:])
        elif head is not None and items and line.startswith("  ") and line.strip():
            items[-1] += " " + line.strip()
    flush()
    return out


def known_limitations(path: Path = CHANGELOG) -> str:
    """The Known limitations sections of the latest release, as Markdown."""
    secs = [s for s in changelog_sections(path) if s[0].lower() != "unreleased"]
    if not secs:
        return "The changelog has no release yet.\n"
    latest = secs[0][0]
    out = []
    for version, head, items in secs:
        if version == latest and head.lower().startswith("known limitations"):
            out += [f"- {i}" for i in items]
    if not out:
        return f"The changelog of {latest} lists no known limitation.\n"
    return f"From the changelog of {latest}:\n\n" + "\n".join(out) + "\n"


def silent_fixes(path: Path = CHANGELOG) -> str:
    """Every fixed entry of the changelog that describes a wrong result, newest release first."""
    rows = []
    for version, head, items in changelog_sections(path):
        if version.lower() == "unreleased" or not _FIX_SECTION.match(head):
            continue
        rows += [f"- **{version}**: {i}" for i in items if SILENT_WORDS.search(i)]
    return "\n".join(rows) + "\n" if rows else "No entry found.\n"


def _source_read(app, docname: str, source: list[str]) -> None:
    data = load()
    text = source[0]
    if docname == "guide/status":
        source[0] = text.replace(PLACEHOLDER, table(data))
        return
    if docname == "limitations":
        source[0] = (text.replace(LIMITS_PLACEHOLDER, known_limitations())
                     .replace(SILENT_PLACEHOLDER, silent_fixes()))
        return
    feats = by_page(data).get(docname)
    if not feats:
        return
    m = _TITLE.search(text)
    if m:
        source[0] = text[:m.end()] + banner(feats, "/guide/status") + text[m.end():]


def setup(app):
    app.connect("source-read", _source_read)
    app.add_config_value("feature_status_source", str(SOURCE), "env")
    return {"parallel_read_safe": True, "parallel_write_safe": True}
