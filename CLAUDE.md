# Standing rules (from the owner)

- Commit as: `git -c user.name="aashaysocial27-maker" -c user.email="357406235+aashaysocial27-maker@users.noreply.github.com" commit`
- End every commit message with the attribution lines the session provides (Co-Authored-By and Claude-Session).
- No model names or IDs in commits, code comments or anything pushed. No pull requests unless asked. Never commit secrets.
- Push straight to `main`, retrying network errors with backoff. Commit and push in small steps.
- Never ask for credentials in the session. Cloud Run deploys are the owner's steps: prepare them and give simple steps.
- Keep the owner's personal details out of anything sent to outside services.
- Cartwheel and everything in it (customers, staff, orders, documents) are invented; say so in every playground.

# This repo: Weekend Projects Labs (Track 9)

Twelve projects from "12 Production AI Projects You Can Build This Weekend". Plan: `docs/PLAN.md`.

- Project N lives in `wklab/pNN_<slug>/` and must follow the **plug-in contract** (checked by `tests/test_portable.py`):
  imports only `llmlab`, `wklab.core` and its own folder; fixtures inside the package, read with `importlib.resources`;
  state in a SQLite file at the `db_path` it is given; exports `META` (with `short`), `CSS`, `build_ui(db_path=None)`,
  `launch()`, `run(...)`, `acceptance(control=True)`.
- Every project has the same panels: ▶ Run it · 💥 Break it · 🛡 Control · ✅ Prove it · 🧾 Trace (`wklab/core/ui.py`).
- Acceptance tests come from the article's "Test it before calling it done". Tests that depend on the control are
  marked `control_matters=True` and MUST fail with the control off (`tests/test_acceptance.py` checks both ways).
- Offline first: every model call goes through `wklab.core.llm.ask_json` with a deterministic simulator.
- Generated fixtures: edit `tools/fixtures_pNN.py`, then `python tools/gen_fixtures.py`.
- Register a new project in `wklab/catalog.py` (module name) to put it in the hub.
- `llmlab/` is copied from fde-projects-labs; keep it in step, and keep `wklab/core/compat.py` listing what wklab uses.
- Check before pushing: `python -m pytest -q && LLMLAB_OFFLINE=1 LLMLAB_NO_LAUNCH=1 python -c "import wklab.hub as h; h.launch()"`
