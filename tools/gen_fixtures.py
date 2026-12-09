"""Rebuild every project's generated fixtures (deterministic). Run from the repo root: python tools/gen_fixtures.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from wklab.core.minipdf import write_pdf  # noqa: E402
import fixtures_p01 as p01  # noqa: E402


def gen_p01():
    out = ROOT / "wklab/p01_evidence_chat/fixtures"
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "stale").mkdir(parents=True, exist_ok=True)
    for folder, docs in (("docs", p01.DOCS), ("stale", p01.STALE)):
        for (doc, ver, title), pages in docs.items():
            write_pdf(out / folder / f"{doc.lower()}-v{ver}.pdf", pages, title=title,
                      meta={"DocId": doc, "Version": ver})
    with open(out / "questions.jsonl", "w") as fh:
        for q in p01.QUESTIONS:
            fh.write(json.dumps(q) + "\n")
    print("p01:", sorted(p.name for p in (out / "docs").iterdir()), "+ stale + questions")


if __name__ == "__main__":
    gen_p01()
