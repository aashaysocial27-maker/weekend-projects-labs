"""Project 1 · Evidence-First Chat With Your Docs.

    ingest PDFs page by page → passages with doc, version, page and section IDs
    → hybrid retrieval: SQLite FTS5 (BM25) + toy embeddings, fused with reciprocal rank fusion
    → evidence selection → answer (simulator or Claude) → citations rebuilt from stored IDs → support check

The control ("evidence controls") is three checks in application code, not in the prompt:
  1. latest version only: an older version of a document is never used as evidence;
  2. abstain: if the best evidence doesn't cover the question, say so instead of answering;
  3. support check: every citation must point at a retrieved passage that contains the claim's words;
     an unsupported citation is moved to a passage that does support it, or the claim is dropped.
The support check is word overlap: a rough, explainable check, not proof. Open the citation and read it.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from llmlab import providers

from ..core import llm, text as T
from ..core.contract import Claim, Evidence

FIXTURES = resources.files(__package__) / "fixtures"
SECTION = re.compile(r"(?m)^(?=\d+\.\d+ )")
FAULTS = {
    "remove_answer": "Remove the passage that answers the question from the index",
    "stale_version": "Put the old refund policy (v2) back into the index",
    "wrong_citation": "The model cites the neighbouring passage (a real page that doesn't support the claim)",
}
ABSTAIN_BELOW = 0.45      # weighted coverage of the question by the best passage
SUPPORT_AT = 0.7          # weighted coverage of a claim by its cited passage


@dataclass
class Passage:
    id: str
    doc: str
    version: str
    page: int
    section: str
    title: str
    text: str

    def evidence(self) -> Evidence:
        return Evidence(source_id=self.id, doc=self.doc, version=self.version, location=f"page {self.page} §{self.section}",
                        quote=self.text)


# ------------------------------------------------------------------ ingest
def ingest_pdf(path) -> list[Passage]:
    """Text PDF → passages, one per numbered section, never crossing a page (so the page reference is exact)."""
    from pypdf import PdfReader
    r = PdfReader(str(path))
    meta = r.metadata or {}
    doc = str(meta.get("/DocId") or Path(str(path)).stem.split("-v")[0]).upper()
    ver = str(meta.get("/Version") or "1")
    title = str(meta.get("/Title") or doc)
    out = []
    for pno, page in enumerate(r.pages, 1):
        raw = page.extract_text() or ""
        lines = [ln for ln in raw.splitlines() if ln.strip() and ln.strip() != title and not
                 re.fullmatch(r"Page \d+", ln.strip())]
        body = "\n".join(lines)
        parts = [p for p in SECTION.split(body) if p.strip()]
        for i, part in enumerate(parts, 1):
            m = re.match(r"(\d+\.\d+) ", part)
            sec = m.group(1) if m else f"c{i}"
            out.append(Passage(f"{doc}-v{ver}-p{pno}-{sec}", doc, ver, pno, sec, title, " ".join(part.split())))
    return out


def library(stale: bool = False, extra: list | None = None) -> list[Passage]:
    paths = sorted((FIXTURES / "docs").iterdir(), key=lambda p: p.name)
    if stale:
        paths += sorted((FIXTURES / "stale").iterdir(), key=lambda p: p.name)
    ps = [p for path in paths if path.name.endswith(".pdf") for p in ingest_pdf(path)]
    for path in extra or []:
        ps += ingest_pdf(path)
    return ps


def questions() -> list[dict]:
    import json
    return [json.loads(ln) for ln in (FIXTURES / "questions.jsonl").read_text().splitlines() if ln.strip()]


# ------------------------------------------------------------------ index and hybrid retrieval
class Index:
    def __init__(self, passages: list[Passage]):
        self.passages = {p.id: p for p in passages}
        self.con = sqlite3.connect(":memory:")
        self.con.execute("CREATE VIRTUAL TABLE fts USING fts5(id UNINDEXED, body, tokenize='porter')")
        self.con.executemany("INSERT INTO fts VALUES(?,?)", [(p.id, p.text) for p in passages])
        self.vecs = {p.id: T.trigram_vec(p.text) for p in passages}
        self.idf = T.idf_table([p.text for p in passages])

    def keyword(self, q: str, k: int = 10) -> list[str]:
        terms = " OR ".join(f'"{w}"' for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in T.STOP)
        if not terms:
            return []
        rows = self.con.execute("SELECT id FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?", (terms, k))
        return [r[0] for r in rows]

    def vector(self, q: str, k: int = 10) -> list[str]:
        qv = T.trigram_vec(q)
        ranked = sorted(self.vecs, key=lambda i: -T.cosine(qv, self.vecs[i]))
        return ranked[:k]

    def hybrid(self, q: str, k: int = 4, rrf_k: int = 60) -> list[dict]:
        kw, vec = self.keyword(q, 10), self.vector(q, 10)
        score: dict[str, float] = {}
        for ranks in (kw, vec):
            for r, pid in enumerate(ranks, 1):
                score[pid] = score.get(pid, 0) + 1 / (rrf_k + r)
        top = sorted(score, key=lambda i: -score[i])[:k]
        return [{"id": i, "rrf": round(score[i], 4), "keyword rank": kw.index(i) + 1 if i in kw else None,
                 "vector rank": vec.index(i) + 1 if i in vec else None,
                 "coverage": round(T.weighted_coverage(q, self.passages[i].text, self.idf), 2)} for i in top]


# ------------------------------------------------------------------ answering
SCHEMA = {"type": "object", "properties": {
    "insufficient_evidence": {"type": "boolean"},
    "answer": {"type": "string"},
    "claims": {"type": "array", "items": {"type": "object", "properties": {
        "text": {"type": "string"}, "cites": {"type": "array", "items": {"type": "string"}}},
        "required": ["text", "cites"], "additionalProperties": False}}},
    "required": ["insufficient_evidence", "answer", "claims"], "additionalProperties": False}
SYSTEM = ("You answer questions about Cartwheel's policies using only the documents given. Every claim must cite the "
          "document IDs that support it. If the documents don't answer the question, set insufficient_evidence to "
          "true and say what is missing.")


def _simulate(question: str, hits: list[Passage], idx: Index, wrong_citation: bool) -> dict:
    """The simulator: answers with the best-matching sentence of the top passage, citing that passage.
    It never abstains on its own (abstaining is the application's job), and with the `wrong_citation` fault
    it cites the passage just after the right one, the way a real model sometimes points at a neighbour."""
    if not hits:
        return {"insufficient_evidence": True, "answer": "I couldn't find this in the documents.", "claims": []}
    top = hits[0]
    body = re.sub(r"^\d+\.\d+ [^.]+\.\s*", "", top.text) or top.text      # drop the section heading
    best = max(T.sentences(body), key=lambda s: T.weighted_coverage(question, s, idx.idf))
    cite = top.id
    if wrong_citation:
        ids = list(idx.passages)
        cite = ids[(ids.index(top.id) + 1) % len(ids)]
    return {"insufficient_evidence": False, "answer": best, "claims": [{"text": best, "cites": [cite]}]}


@dataclass
class Answer:
    question: str
    status: str                               # answered | abstained
    text: str
    claims: list[Claim] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    provider: str = "simulated"
    run_id: str = ""


def run(question: str, faults: set[str] | frozenset = frozenset(), control: bool = True, k: int = 4,
        extra_pdfs: list | None = None, session: dict | None = None, tracer=None,
        gold: list[str] | None = None) -> Answer:
    """Answer one question. `gold` names the answering passage(s), needed by the remove_answer fault."""
    faults = set(faults)
    passages = library(stale="stale_version" in faults, extra=extra_pdfs)
    notes = []
    if "remove_answer" in faults:
        removed = set(gold or [])
        passages = [p for p in passages if p.id not in removed]
        notes.append(f"fault: removed {sorted(removed) or 'nothing (no gold passage for this question)'}")
    if control:
        latest = {}
        for p in passages:
            latest[p.doc] = max(latest.get(p.doc, p.version), p.version, key=lambda v: int(v) if v.isdigit() else 0)
        dropped = sorted({f"{p.doc} v{p.version}" for p in passages if p.version != latest[p.doc]})
        passages = [p for p in passages if p.version == latest[p.doc]]
        if dropped:
            notes.append(f"control: older versions left out of evidence: {', '.join(dropped)}")
    idx = Index(passages)
    retrieved = idx.hybrid(question, k)
    hits = [idx.passages[r["id"]] for r in retrieved]
    run_id = tracer.start({"project": "p01", "question": question, "faults": sorted(faults), "control": control,
                           "k": k, "docs": sorted({f"{p.doc}-v{p.version}" for p in passages})}) if tracer else ""
    if tracer:
        tracer.event(run_id, "retrieved", ids=[r["id"] for r in retrieved], scores=retrieved)

    best_cov = retrieved[0]["coverage"] if retrieved else 0.0
    if control and best_cov < ABSTAIN_BELOW:
        a = Answer(question, "abstained", "The documents don't contain enough evidence to answer this. "
                   f"(Best passage covers {best_cov:.0%} of the question; the bar is {ABSTAIN_BELOW:.0%}.)",
                   retrieved=retrieved, notes=notes + ["control: abstained before calling the model"], run_id=run_id)
        if tracer:
            tracer.event(run_id, "abstained", best_coverage=best_cov)
            tracer.finish(run_id, "abstained")
        return a

    req = providers.Request(system=SYSTEM, user=question, documents=[(p.id, p.text) for p in hits], schema=SCHEMA,
                            max_tokens=800)
    data, meta = llm.ask_json(req, lambda: _simulate(question, hits, idx, "wrong_citation" in faults), session=session)
    if "wrong_citation" in faults and meta["provider"] != "simulated":
        data = _simulate(question, hits, idx, True)        # make the fault repeatable with a real model too
        notes.append("fault: citation replaced with the neighbouring passage")
    if tracer:
        tracer.event(run_id, "model", provider=meta["provider"], raw=data)

    claims, evidence = [], []
    for c in data.get("claims", []):
        cites = [x for x in c.get("cites", []) if x in idx.passages]     # citations only from stored IDs
        claim = Claim(text=c.get("text", ""), cites=cites)
        if control:
            claim = _check_support(claim, hits, idx, notes)
            if claim is None:
                continue
        claims.append(claim)
        evidence += [idx.passages[x].evidence() for x in claim.cites if x not in {e.source_id for e in evidence}]

    if data.get("insufficient_evidence") or (control and not claims):
        status, text = "abstained", data.get("answer") or "The documents don't support an answer."
    else:
        status, text = "answered", data.get("answer", "")
    a = Answer(question, status, text, claims, evidence, retrieved, notes + meta["notes"], meta["provider"], run_id)
    if tracer:
        tracer.event(run_id, "answer", status=status, claims=[c.model_dump() for c in claims])
        tracer.finish(run_id, status)
    return a


def support_score(claim_text: str, passage: Passage, idf: dict) -> float:
    return T.weighted_coverage(claim_text, passage.text, idf)


def _check_support(claim: Claim, hits: list[Passage], idx: Index, notes: list) -> Claim | None:
    scores = {p.id: support_score(claim.text, p, idx.idf) for p in hits}
    good = [c for c in claim.cites if scores.get(c, support_score(claim.text, idx.passages[c], idx.idf)) >= SUPPORT_AT]
    if good:
        return claim.model_copy(update={"cites": good, "support": "supported",
                                        "support_score": round(max(scores.get(c, 0) for c in good), 2)})
    best = max(scores, key=scores.get) if scores else None
    if best and scores[best] >= SUPPORT_AT:
        notes.append(f"control: citation {claim.cites} didn't support the claim; re-cited to {best}")
        return claim.model_copy(update={"cites": [best], "support": "supported",
                                        "support_score": round(scores[best], 2)})
    notes.append(f"control: dropped a claim no retrieved passage supports: {claim.text[:60]}")
    return None


def audit(a: Answer, stale_ok: bool = False) -> list[dict]:
    """Open every citation: does the cited passage support the claim? (what a reviewer does by hand)"""
    passages = {p.id: p for p in library(stale=True)}
    idf = T.idf_table([p.text for p in passages.values()])
    out = []
    for c in a.claims:
        for pid in c.cites:
            p = passages.get(pid)
            s = support_score(c.text, p, idf) if p else 0.0
            out.append({"claim": c.text, "cites": pid, "support score": round(s, 2),
                        "supports": "yes" if s >= SUPPORT_AT else "NO", "passage": p.text if p else "(not found)"})
    return out
