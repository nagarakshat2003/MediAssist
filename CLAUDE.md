# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

MediAssist is a FastAPI backend that performs AI-assisted medical triage: a patient's symptoms/age/gender/history go in, and a triage report (level, confidence, department assignment, wait estimate) comes out. A deterministic "red flag" rule engine acts as a safety override that runs before any LLM call, so unsafe symptom combinations are never left to model judgment.

## Commands

**Setup**
```bash
source venv/bin/activate   # or .venv, depending on which env you're using
pip install -r requirements.txt
cp .env.example .env       # then set API_KEY and the settings for your LLM_PROVIDER
```

**Run the server**
```bash
uvicorn main:app --reload
```
Docs at `http://localhost:8000/docs`.

**Tests**
```bash
pytest tests/                                   # full suite
pytest tests/test_triage.py -v                  # one file
pytest tests/test_triage.py::test_triage_red_flag_cardiac -v   # one test
```
No manual test-DB setup is needed — `tests/test_triage.py` monkeypatches `sqlalchemy.create_engine` (forcing `StaticPool`) and sets `DATABASE_URL=sqlite://` at import time, before `app.db`/`main` are imported. Any new test module that goes through the FastAPI `TestClient` needs to do the same dance or import from a module that already has.

**Scripts outside `app/`** (e.g. `scratch/`) need the project root on the path:
```bash
export PYTHONPATH=$PYTHONPATH:. && python scratch/your_script.py
```

**Docker**: `Dockerfile` builds on `python:3.11-slim` and runs `uvicorn main:app --host 0.0.0.0 --port 8000`. Note the CI matrix (`.github/workflows/ci.yml`) tests Python 3.10–3.12; if you're on a newer interpreter (project has been run against 3.14), be prepared for some pinned dependency versions in `requirements.txt` to need bumping for compatibility (pydantic-core, SQLAlchemy, and httpx have all needed newer pins than originally specified to build/import cleanly on 3.14).

## Architecture

**Layered: Controller → Service → Storage.** This is enforced, not just a suggestion:
- `app/controllers/` — HTTP handling, Pydantic validation, injects `db: Session = Depends(get_db)`. Endpoints are plain `def` (blocking LLM calls must not run on the event loop). All routes on the triage router require the `X-API-Key` header (`auth.py`); the server returns 503 while `API_KEY` is unset.
- `app/services/` — all business logic; orchestrates storage calls and owns transaction boundaries.
- `app/storage.py` — pure CRUD via SQLAlchemy. No business logic, no session ownership decisions.

**Session-passing pattern for transactions:** a session is created once in the controller and threaded down through the service layer as an optional `db=None` argument to storage functions. Storage functions never call `db.commit()` — the service layer does, after all related storage calls for that request complete. When a session is passed in, storage functions must still `session.flush()` before `session.refresh()` (autoflush is disabled project-wide), since `refresh()` requires the row to already be persisted. Don't open a new session inside a storage function if one was passed in — that's a session leak.

**Triage flow** (`app/services/triage_service.py:process_triage_submission`):
1. `red_flag_service.detect_red_flags()` checks deterministic patterns first (e.g. chest pain + shortness of breath → `EMERGENCY`/`CARDIAC_EVENT_RISK`). If a red flag fires, the LLM is never called — this is the safety override.
2. Otherwise, falls through to `llm_triage_service.assess_symptoms_llm()`, which runs before any database write.
3. `department_service.match_department_for_triage_level()` releases any slot the patient already holds, filters to departments that accept the triage level and have free slots (Pediatrics only for patients under 18), prefers the most slots (ties alphabetical), takes one atomically, records it in `slot_reservations`, and returns a `capacity_flag` (`HIGH`/`MEDIUM`/`LOW`/`NO_CAPACITY`) based on slots before the decrement. `POST /discharge/{patient_id}` releases the slot. Escalation goes through the same path and writes both report tables.

**LLM integration is a Strategy pattern** under `app/services/llm/`:
- `base.py` defines the `LLMTriageStrategy` ABC (one method: `assess(submission) -> TriageAssessment`), the shared prompt template, and the `TriageAssessment` Pydantic model used as the LangChain structured-output schema.
- `ollama_strategy.py` / `gemini_strategy.py` each wrap a LangChain chat model (`ChatOllama` / `ChatGoogleGenerativeAI`) and call `.with_structured_output(TriageAssessment)` — no manual JSON parsing.
- `anthropic_strategy.py` uses the official `anthropic` SDK (`beta.messages.parse`) rather than LangChain, whose default structured output forces a tool call that Claude Opus 5.5 rejects. It raises on refusal or truncation.
- `factory.py:get_llm_strategy()` (cached with `lru_cache`) picks the strategy based on the `LLM_PROVIDER` env var (`"ollama"` default, `"gemini"` or `"anthropic"`).
- `llm_triage_service.py:assess_symptoms_llm()` is the only public entry point callers use, and the **single error boundary**: strategies let exceptions propagate (network errors, bad API key, misconfigured `LLM_PROVIDER`, structured-output validation failures); this function is the one place that catches them and re-raises them as `LLMUnavailableError` (`timed_out=True` when a timeout is anywhere in the cause chain). `POST /triage` turns that into 504 (timeout) or 503 (down/misconfigured) with `Retry-After`; because the LLM runs before any database write, no report is stored and no slot is taken. Never substitute a guessed triage level for a failed assessment. Do not add per-strategy error handling — the boundary is centralized here on purpose.
- `app/utilities/json_utils.json_from_llm()` still exists but is no longer used by this flow — it predates the LangChain structured-output migration.

**Config** (`app/config.py`) uses a hand-rolled `.env` loader (not `python-dotenv`) that only sets `os.environ` keys not already set. `OLLAMA_URL` is the Ollama server root (e.g. `http://localhost:11434`), not a specific REST path — `ChatOllama` appends its own path.

**Logging**: centralized via `app/services/logging_service.py:setup_logging()`, called once in `main.py` before the `FastAPI()` app is constructed. Use `logger.info()`/`logger.debug()`/`logger.error(..., exc_info=True)` — avoid `print()`.
