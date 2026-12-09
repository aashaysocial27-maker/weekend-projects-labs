# Plan: the "Weekend Projects" Playground (12 production AI projects)

The source is the article *12 Production AI Projects You Can Build This Weekend*. Its main idea is
**"pick one real workflow, then make its failures visible."** The playground is built around that idea.
Every project gets the same four panels: **Run it → Break it → Turn the control on → Prove it**.

The plan follows the conventions already used in your lab repos (`rag-concepts-labs`, `fde-projects-labs`,
`helpdesk-labs`, `Evals-labs`, `ai-agents-labs`, `ai-security-labs`). It does not introduce a new style.

---

## 1. What I reused from your other projects

| Convention in your repos | Where I saw it | How the playground uses it |
|---|---|---|
| Shared `llmlab/` (keys, models, providers, $2 budget cap, offline/sim mode, recorded answers) | `fde-projects-labs/llmlab/providers.py` | Copied in unchanged. Every LLM call goes through `providers`, so there are no new key or budget rules. |
| Offline "simulated model" that makes each real model's typical mistakes, labelled *simulated* | FDE P1 README, `llmlab/sim.py` | **Central here.** Failures must be repeatable, so the sim model fails on purpose and in a fixed way. |
| Gradio playground: `build_ui()` + `CSS` + `launch()`, views as plain functions tested without a browser | `raglab/playground.py`, `fdelab/pN/playground.py` | Same pattern: one view function per panel, plus pytest on the views. |
| One package per project: `fdelab/pN/` | `fde-projects-labs/CLAUDE.md` | `wklab/pNN/` for each of the 12. |
| Colab notebooks with ✏️ exercises, auto-checks and `solutions/`, built from `tools/nblabs/projectNN.py` | FDE + RAG repos | Phase 3 (optional; the playground comes first). |
| Golden sets / red-team files as JSONL under `data/` | `helpdesk-labs/data/golden`, `data/redteam` | The fixtures for each project's acceptance tests. |
| Cloud Run deploy script with one service per playground | `fde-projects-labs/deploy/cloudrun.sh` | `deploy/cloudrun.sh` with a hub service plus optional per-project services. |
| Standing rules in `CLAUDE.md` (commit identity, no model IDs pushed, invented data, push to main) | `fde-projects-labs/CLAUDE.md` | Copied into the new repo's `CLAUDE.md`. |

**Code that can likely be reused for specific projects.** I judged these from file and module names only. Each one
needs to be read before it is reused.

- P1 Evidence chat and P2 RAG eval: `raglab/` (ingest, parse, chunk, BM25/hybrid `retrieve`, `answer` with
  citations, `measure` with recall@k/MRR/nDCG, `golden.jsonl`).
- P2 eval dashboard: FDE P5 *Prove It Before You Ship It* (eval harness and release gate), `llmlab/judge.py`.
- P3 Support copilot: `helpdesk-labs` PowerCo `policies.md`, FDE P4 *Refunds Without Regret* (guardrails).
- P4 Incident timeline: `helpdesk-labs/data/deploy/incident_*_SIMULATED.csv`, `canary_SIMULATED.csv`.
- P6 NL data analyst: FDE P3 *Talk to the 1998 Database* (text-to-SQL).
- P9 Injection lab: `helpdesk-labs/data/redteam/lab03_attacks.jsonl`, `llmlab/injection.py`, `ai-security-labs`.
- P10 Agent recovery: FDE P1 ERP export with idempotency keys, FDE P4 agent, `helpdesk-labs` lab05 ticket agent.

---

## 2. Key decisions (my recommendations)

1. **New repo `weekend-projects-labs`** (Track 9), with the same layout as `fde-projects-labs`. The 12 projects are
   smaller than the FDE ones and teach one production discipline each, so they belong in their own track.
2. **Gradio, not Streamlit.** The article suggests Streamlit, but every playground and the Cloud Run script you
   already have use Gradio. Approval state is persisted in SQLite either way, which is what the article actually
   asks for.
3. **One hub app with 12 tabs**, and each project also exposes `build_ui()` so it can be deployed on its own, the
   way the FDE playgrounds are.
4. **One invented company across all 12 projects**, so the fixtures connect to each other. Suggestion:
   **Cartwheel** (the e-commerce client from FDE P4). It covers refund, shipping and warranty policies (P1, P3),
   support tickets (P3, P10), an orders database (P6), a cloud bill (P5), a checkout incident (P4), a checkout PRD
   (P8), a meeting about launching checkout (P11), and a small `cartwheel-api` Python repo with issues (P7, P12).
   It is labelled *invented* everywhere.
5. **Offline-first.** Every tab works with no key: a deterministic sim model plus toy embeddings. With a key, the
   same buttons call real models through `llmlab.providers`, under the $2 budget cap.

---

## 3. Repo layout

```
weekend-projects-labs/
  CLAUDE.md  README.md  requirements.txt
  llmlab/                      # copied from fde-projects-labs (unchanged)
  wklab/
    core/
      trace.py                 # run_id, config hash, prompt/source versions, timings → SQLite `runs`, `events`
      contract.py              # Pydantic base: Unknown/Missing values, Evidence(source_id, version, span)
      store.py                 # one SQLite file per playground session (survives refresh), reset button
      acceptance.py            # @acceptance("name") registry → runs the article's tests, shows ✅/❌ in the UI
      faults.py                # fault injectors: drop_passage, lose_response, delay_log, swap_recipient …
      ui.py                    # the 4-panel template: Run | Break it | Control | Prove it (+ Trace drawer)
    data/cartwheel/            # shared invented universe (policies, tickets, orders.db, billing.csv, …)
    p01_evidence_chat/  … p12_code_explorer/
       pipeline.py  schema.py  controls.py  fixtures/  playground.py  test_acceptance.py
    hub.py                     # 12 tabs + "pick by skill" landing page + global trace viewer
  tests/                       # pytest: views, controls, acceptance (offline)
  tools/                       # gen_fixtures.py (seeded), build_notebooks.py (phase 3)
  deploy/cloudrun.sh
  docs/portfolio/pNN_*.md      # phase 3
```

### The 4-panel template (`core/ui.py`), used by every tab

| Panel | What it shows |
|---|---|
| **▶ Run it** | The happy path. Input, output and evidence side by side. |
| **💥 Break it** | Checkboxes for the project's fault injectors (from the article's "Test it before calling it done"). |
| **🛡 Control** | A toggle for the project's main control (abstain, approval gate, SQL policy, idempotency key, etc.) so you can see the outcome with and without it. |
| **✅ Prove it** | Runs the acceptance tests live and shows ✅/❌ per test, the run ID and a link to the trace. |
| Trace drawer | Run ID, config, source and prompt versions, evidence IDs, proposed vs executed actions, approval IDs, errors. |

This covers the article's shared requirements in one place for all 12 projects: *"Give every project a way to
explain itself"* (contract, repeatable eval set, trace, controls where actions happen).

---

## 4. The 12 tabs

| # | Tab | Fixture (Cartwheel, invented) | 💥 Break it | 🛡 Control | ✅ Acceptance tests (from the article) |
|---|---|---|---|---|---|
| 1 | Evidence-First Chat | 5 policy PDFs, 10 questions (2 unanswerable) | Remove the answering passage; cite a stale version | Abstain when evidence is missing; citations built from stored IDs | Answer narrows or abstains; every citation's span supports its claim |
| 2 | RAG Eval Dashboard | 20 reviewed questions + held-out split, 2 retriever configs | A config where retrieval improves but the answer adds an unsupported claim | Separate retrieval and answer scores; corpus/chunk snapshot check | 3 hand-checked rankings match; the disagreement shows up; the held-out set is never used for tuning |
| 3 | Support Copilot + Approval | 3 policies, 6 tickets, mock outbox | Send before approval; change the recipient after approval; reuse a consumed approval | Approval bound to a payload hash, checked at execution | All 5 cases are blocked or deduplicated; state survives a refresh |
| 4 | Incident Timeline | Deploy export, app logs, alerts | Delayed log, timezone offset, clock-uncertain event | Event time vs observed time; facts kept separate from hypotheses | Distinctions preserved; deploy at 10:02 → errors at 10:05 is shown as a *lead* with evidence, not as a cause |
| 5 | Cost Anomaly Explainer | billing.csv with a +$60 spike (compute +$55, storage +$5) | Zero-baseline service; mixed cost basis | Numbers come from DuckDB SQL; the model only explains | Contributions sum to the delta; every number in the brief matches the computed results; no divide-by-zero |
| 6 | NL Data Analyst | orders.db (products, orders, items) | Write statement, forbidden table, multiple statements, expensive join | SQLGlot allowlist + read-only URI + authorizer + progress handler | Rejected or bounded; DB hash unchanged; "top products" shows its stated assumptions |
| 7 | Issue → Repro Plan | 10 saved issues (detailed, vague, conflicting, one PR) | "The app crashes." | `Unknown` fields allowed; ask instead of guessing; PRs filtered out | No invented browser version; no "reproduced" claim; owner stays unresolved |
| 8 | PRD → Test Cases | checkout PRD with one ambiguous retry rule | The ambiguous rule | Stable IDs R→AC→TC; ambiguity list | Clear requirements covered; the ambiguous rule stays flagged; links are checkable |
| 9 | Injection Firewall Lab | 10 malicious docs + benign controls, fake canary, mock tools | Forced or simulated forbidden tool proposal | Tool allowlist, argument checks, execution gate, output canary check | Three outcomes kept separate (resisted / blocked / leaked); benign tasks still pass |
| 10 | Agent Approvals & Recovery | Mock ticket service with an `operation_id` unique key | Interrupt before approval; restart while waiting; fail before execution; **lose the response after commit** | Operation ID + argument hash; reconcile before retrying | Exactly one ticket after a replay; changed arguments need a new approval |
| 11 | Meeting Decisions Tracker | Timestamped transcript | "Maybe Maya could own this"; "next Friday" | Evidence span required; null when the transcript is silent | Commitment vs suggestion told apart; missing deadline stays empty; spans open correctly |
| 12 | Codebase Explorer | small `cartwheel-api` repo pinned to a commit | Query a feature that doesn't exist; edit the repo after indexing | Index version shown; relations labelled parsed / inferred / confirmed | Route, auth function and tests found; missing feature reported; stale-index warning |

P10 uses a plain Python state machine at first, with LangGraph as an optional extension, to keep dependencies
small and the mechanics visible. This matches the article's own alternative.

---

## 5. Build order (phases)

**Phase 0: skeleton (½ day)**
- Create the repo, copy in `llmlab/` and `CLAUDE.md` rules, set up `requirements.txt` (gradio, pydantic, duckdb,
  sqlglot, pypdf, pandas, pytest).
- `pyproject.toml` so the repo is pip-installable (needed for §8), plus `tests/test_portable.py`.
- `wklab/core/*` plus the 4-panel template and the hub with 12 placeholder tabs and a "pick by skill" landing page.
- `tools/gen_fixtures.py` generates the Cartwheel universe (seeded, all labelled invented).

**Phase 1: three flagship tabs, one from each step of the article's ladder (1–2 days)**
- **P1** Evidence chat (retrieval).
- **P3** Support copilot (approval gate).
- **P10** Agent recovery (idempotency).

These three prove the template. P3 and P10 share the approval and operation-store code.

**Phase 2: the remaining nine (≈ 1 tab per half day)**
- Order, chosen to reuse what is already built: P2 (reuses P1) → P9 (reuses P3 gate) → P6 → P5 → P4 → P11 → P8 →
  P7 → P12.

**Phase 3: learning material (optional, the same as the FDE track)**
- One Colab notebook per project (✏️ exercises + solutions), portfolio kit `docs/portfolio/pNN_*.md` (story,
  failure reproduced, control added, evidence), README table with Colab links.

**Phase 4: ship**
- `deploy/cloudrun.sh` (hub plus optional per-project services). You run it in Cloud Shell; I prepare it.

---

## 6. Definition of done (per tab)

- Works with no key (sim model), and the result is clearly labelled *simulated*.
- Every acceptance test from the article passes in `pytest` **and** shows ✅ in the "Prove it" panel.
- Turning the control off makes at least one acceptance test fail visibly. That is the lesson the tab teaches.
- The trace for any run can be opened and shows its evidence IDs and versions.
- State that matters (approvals, receipts, operations) survives a browser refresh and an app restart.
- Check command:
  `pytest -q && LLMLAB_OFFLINE=1 LLMLAB_NO_LAUNCH=1 python -c "import wklab.hub"`

---

## 7. Decided

- New repo `weekend-projects-labs` · Gradio · Cartwheel (invented) · playground first, notebooks later.

## 8. Portability: each project can be placed into a previous project

Goal: any weekend project (e.g. P3 approval copilot) can be dropped into `fde-projects-labs`, `helpdesk-labs`,
`rag-concepts-labs` or listed on the site, **without copying code**.

**The plug-in contract.** Every `wklab/pNN_*/` package must satisfy all of these:
1. **Self-contained.** It imports only `llmlab`, `wklab.core` and its own folder. It never imports another
   `pNN` (shared code moves into `wklab/core`).
2. **Owns its data.** Fixtures sit inside the package and are loaded with `importlib.resources`. They are not
   read from a repo-root `data/` path.
3. **Owns its state.** It takes `db_path` as a parameter, with a default of its own SQLite file, so it never
   collides with the host project's database.
4. **Standard entry points.** It exposes all of these:
   - `META`: id, title, skill, invented-company note.
   - `build_ui() -> gr.Blocks`: the four panels.
   - `CSS`.
   - `launch()`.
   - `run(...)`: a plain function, usable from a notebook.
   - `acceptance()`: returns the test results.
5. **Data is configurable.** The company name and fixtures are set by a `Universe` object (default: Cartwheel).
   A host project can pass its own, e.g. PowerCo in `helpdesk-labs` or ExampleBank in `rag-concepts-labs`.

**How a host project uses it** (about 5 lines):

```python
# requirements.txt in the host repo
weekend-projects-labs @ git+https://github.com/aashaysocial27-maker/weekend-projects-labs@v0.3.0
```
```python
# inside the host's build_ui()
from wklab.p03_support_copilot import build_ui as p03_ui, META as p03
with gr.Tab(p03["title"]):
    p03_ui(embed=True)          # embed=True: no outer page chrome, reuses the host's theme
```

**Guard-rails:**
- **`llmlab` version.** The FDE repo copies `llmlab/` in by hand. When a weekend project goes into another repo,
  that repo's `llmlab` must offer the same functions. `wklab` checks for `llmlab.providers` and `llmlab.sim`
  features and fails loudly if they are missing. Longer term, `llmlab` should become one pinned package that
  every repo installs.
- **Releases are tagged** (`v0.x.0`), so host projects pin a known-good version.
- **CI test** `tests/test_portable.py`: imports each `pNN` in a clean venv with only `llmlab` installed, and
  mounts it inside a dummy host `gr.Blocks` with a temporary `db_path`.
- **Cloud Run.** The host's `deploy/cloudrun.sh` needs no change, because `wklab` arrives through
  `requirements.txt`.
