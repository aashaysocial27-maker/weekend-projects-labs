# Weekend Projects Labs

Twelve small production AI projects, from *12 Production AI Projects You Can Build This Weekend*, built around one
idea: **pick one real workflow, then make its failures visible.**

Every project has the same five panels:

| Panel | What you do there |
|---|---|
| **▶ Run it** | The happy path, with the evidence beside the output |
| **💥 Break it** | Trigger the failure the article says to test (remove the evidence, lose a response, change a recipient…) |
| **🛡 Control** | Switch the project's control on or off and see the difference |
| **✅ Prove it** | Run the acceptance tests live, with the control on and off |
| **🧾 Trace** | Every run's ID, configuration hash, evidence IDs, proposed vs executed actions |

Switch a control off and its acceptance tests fail. That failure is the lesson.

> **Cartwheel**, the online store in every project, and its customers, staff, orders and documents are **invented**.

## The projects

| # | Project | Skill | Status |
|---|---|---|---|
| 1 | **Evidence-First Chat With Your Docs** | Retrieval and citations | ✅ ready |
| 2 | RAG Evaluation Dashboard | Retrieval and answer evaluation | next |
| 3 | **Support Reply Copilot With Approval** | Grounding and execution permissions | ✅ ready |
| 4 | Incident Timeline Investigator | Event normalisation and uncertainty | planned |
| 5 | Cloud Cost Anomaly Explainer | Tool use and reproducible analysis | planned |
| 6 | Natural-Language Data Analyst, Safely | Schema grounding and restricted SQL | planned |
| 7 | GitHub Issue → Reproduction Plan | Structured extraction and API integration | planned |
| 8 | PRD-to-Test-Case Generator | Decomposition and requirements coverage | planned |
| 9 | Prompt-Injection Firewall Lab | Trust boundaries and defence testing | planned |
| 10 | **AI Agent With Approvals and Recovery** | State, approvals and idempotency | ✅ ready |
| 11 | Meeting Decisions Tracker | Evidence-backed extraction | planned |
| 12 | Codebase Architecture Explorer | Code retrieval and dependency reasoning | planned |

Results with the simulator (`python -m pytest -q`):

| Project | Control ON | Control OFF | What breaks without the control |
|---|---|---|---|
| 1 · Evidence chat | 5/5 | 1/5 | answers unanswerable questions, answers after its evidence is removed, cites passages that don't support the claim, cites the old policy |
| 3 · Support copilot | 8/8 | 3/8 | sends before approval, after the recipient changed, after in-place tampering, after rejection, and twice on one approval |
| 10 · Agent recovery | 8/8 | 5/8 | a lost response becomes two tickets, a redelivered operation becomes two tickets, changed arguments run on an old approval |

## Run it

```bash
pip install -r requirements.txt
python -m wklab.hub                 # all projects: http://127.0.0.1:7860
```

```python
from wklab.p03_support_copilot import launch
launch()                            # one project (in Colab: prints a public link)
```

**No key needed.** Without a Claude key a fixed simulator answers. It makes the same mistakes every time, so every
failure can be repeated, and the playground says *Simulated model*. Set `ANTHROPIC_API_KEY` to use Claude through the
shared `llmlab` (spending stops at $2 a session unless you raise it). The controls are in application code, so they
behave the same either way.

State that matters (approvals, receipts, operations, traces) is in SQLite under `~/.wklab` (`WKLAB_HOME` to change).

## Use a project in another repo

Every project follows one plug-in contract, so it can be placed inside another lab's playground (fde-projects-labs,
helpdesk-labs, rag-concepts-labs…) without copying code.

```text
# the host repo's requirements.txt
weekend-projects-labs @ git+https://github.com/aashaysocial27-maker/weekend-projects-labs@v0.1.0
```

```python
# inside the host's build_ui()
from wklab import p03_support_copilot as p03

with gr.Tab(p03.META["title"]):
    p03.build_ui(db_path="data/p03.db")      # built inside the tab = shown in the tab
```

The contract, checked by `tests/test_portable.py`:

1. A project imports only `llmlab`, `wklab.core` and its own folder.
2. Its fixtures live inside the package, so they travel with it.
3. Its state goes to the `db_path` it's given, never to the host's database.
4. It exports `META`, `CSS`, `build_ui(db_path=None)`, `launch()`, `run(...)` and `acceptance(control=True)`.

**About `llmlab`.** This package ships its own `llmlab`, but a host repo's copied `llmlab/` folder comes first on the
path. If that copy is too old, importing a project fails straight away and names what's missing
(`wklab/core/compat.py`). Pin a tag (`@v0.1.0`) so the host gets a known-good version.

## Layout

```
wklab/core/        storage, traces, evidence records, acceptance runner, model call, shared UI panels, mini PDF writer
wklab/pNN_*/       one project: pipeline, acceptance tests, playground, fixtures/
wklab/hub.py       all projects in one app;  wklab/catalog.py  the twelve projects and their status
llmlab/            keys, models, providers, spending cap (shared with the other lab repos)
tools/             gen_fixtures.py and the source text of generated fixtures
deploy/cloudrun.sh deploy the hub (and single projects) to Cloud Run
docs/PLAN.md       the build plan
```

## Deploy

**Vercel** (connected to this repo): it runs `app.py` (`app:app`, set in `pyproject.toml`). Fine for a quick demo,
with two limits of serverless hosting: demo data lives in the instance's `/tmp` and resets when the instance is
recycled, and if a browser session is routed to a different instance mid-session, Gradio shows an error and you reload.
Add `ANTHROPIC_API_KEY` in Vercel's environment variables to use Claude instead of the simulator.

**Cloud Run** (the dependable option: one instance, session affinity). In Google Cloud Shell:

```bash
git clone https://github.com/aashaysocial27-maker/weekend-projects-labs && bash weekend-projects-labs/deploy/cloudrun.sh
```
