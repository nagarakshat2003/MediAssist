# LLM Triage Strategy Pattern + LangChain Integration

Date: 2026-08-06

## Purpose

`app/services/llm_triage_service.py` currently hard-codes a single LLM
provider (Ollama, called via raw `requests` calls to `OLLAMA_URL`). We want
to add Gemini as a second provider without duplicating the triage prompt
logic or touching callers, and standardize both providers on LangChain so
they share one abstraction and get schema-validated structured output
instead of manual JSON string parsing.

## Non-goals

- No per-request provider selection (only process-wide, via env var).
- No change to the red-flag safety system or `triage_service.py`'s public
  contract.
- No UI/API surface for choosing a provider.

## Architecture

New subpackage `app/services/llm/`:

- **`base.py`**
  - `TriageAssessment(BaseModel)`: `triage_level: str`, `confidence_score: float`,
    `reasoning: str`. This is the schema passed to LangChain's
    `.with_structured_output()` on both chat clients.
  - `LLMTriageStrategy(ABC)`: one abstract method,
    `assess(submission: SymptomSubmission) -> TriageAssessment`.
  - `build_triage_prompt(submission: SymptomSubmission) -> str`: the shared
    prompt template (ported from the current `assess_symptoms_llm`), used by
    both strategies so the wording only exists in one place.

- **`ollama_strategy.py`**
  - `OllamaStrategy(LLMTriageStrategy)`, backed by `langchain_ollama.ChatOllama`
    constructed with `base_url=OLLAMA_URL`, `model=MODEL_NAME`.
  - `.assess()` builds the prompt via `build_triage_prompt`, calls
    `ChatOllama(...).with_structured_output(TriageAssessment).invoke(prompt)`,
    returns the resulting `TriageAssessment`.

- **`gemini_strategy.py`**
  - `GeminiStrategy(LLMTriageStrategy)`, backed by
    `langchain_google_genai.ChatGoogleGenerativeAI` constructed with
    `api_key=GEMINI_API_KEY`, `model=GEMINI_MODEL_NAME`.
  - Same `.assess()` shape as `OllamaStrategy`.

- **`factory.py`**
  - `get_llm_strategy() -> LLMTriageStrategy`, decorated with
    `functools.lru_cache(maxsize=None)` so the chat client is constructed
    once per process, not per request.
  - Reads `LLM_PROVIDER` (`"ollama"` default). Raises `ValueError` for any
    other value, naming the invalid value and the two valid options. Note:
    because `assess_symptoms_llm` wraps the factory call in its own
    try/except (see Error handling below), a misconfigured `LLM_PROVIDER`
    does not crash the app at startup — it surfaces as a `STANDARD` fallback
    on the first triage request, with the `ValueError` message included in
    `reasoning`. This is a deliberate consequence of centralizing error
    handling in one place rather than duplicating it per strategy.

`llm_triage_service.py` is rewritten as a thin wrapper and keeps its current
public signature:

```python
def assess_symptoms_llm(submission: SymptomSubmission) -> Tuple[str, float, str]:
    try:
        strategy = get_llm_strategy()
        assessment = strategy.assess(submission)
        return assessment.triage_level, assessment.confidence_score, assessment.reasoning
    except Exception as e:
        logger.error("LLM assessment failed", exc_info=True)
        return "STANDARD", 0.0, f"LLM Assessment failed: {e}"
```

This is the only change visible to `triage_service.py` — its import
(`from app.services.llm_triage_service import assess_symptoms_llm`) and the
tuple contract stay identical.

`app/utilities/json_utils.json_from_llm` becomes unused by this path (LangChain's
structured output replaces manual JSON parsing) and is left in place, since
nothing else in the codebase currently references it besides this service —
removal is out of scope for this change and not required for it to work.

## Data flow

1. `triage_service.process_triage_submission` calls `assess_symptoms_llm(submission)`,
   unchanged.
2. `assess_symptoms_llm` calls `get_llm_strategy()` (cached after first call).
3. The strategy builds the prompt, invokes its LangChain chat client with
   `.with_structured_output(TriageAssessment)`, and returns a validated
   `TriageAssessment`.
4. `assess_symptoms_llm` unpacks it into the existing 3-tuple.

## Error handling

Strategies do **not** catch exceptions internally — network failures, auth
errors, and structured-output validation failures all propagate up.
`assess_symptoms_llm` is the single catch boundary and reproduces today's
exact fallback: `("STANDARD", 0.0, f"LLM Assessment failed: {e}")`. This
centralizes what is currently duplicated-by-copy-paste risk if each strategy
caught its own errors, and matches the existing safety posture: the
red-flag system is the real safety net, so an LLM failure degrades to
`STANDARD` rather than crashing the request.

The existing `print(f"LLM Response: {data}")` debug line is replaced with
`logger.error(..., exc_info=True)` on the failure path, per this repo's
logging convention (AGENTS.md: avoid `print()`, use the centralized logger).

## Config

`app/config.py` additions:

```python
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.0-flash")
```

`.env.example` additions:

```
LLM_PROVIDER=ollama
GEMINI_API_KEY=
GEMINI_MODEL_NAME=gemini-2.0-flash
```

## Dependencies

Add to `requirements.txt` (Application dependencies section):

```
langchain-core==1.5.3
langchain-ollama==1.1.0
langchain-google-genai==4.3.2
```

Verified installable via `pip install --dry-run` against this project's
`.venv` (Python 3.14.6) with no conflicts against the currently pinned
`pydantic==2.13.4`.

## Testing

New `tests/test_llm_strategies.py`:

- `OllamaStrategy.assess` and `GeminiStrategy.assess` return the correct
  tuple-equivalent `TriageAssessment` when the underlying chat client is
  mocked to return a canned structured response.
- `get_llm_strategy()` returns `OllamaStrategy` / `GeminiStrategy` based on
  `LLM_PROVIDER`, and raises `ValueError` for an unrecognized value.
- `assess_symptoms_llm` returns the `STANDARD`/`0.0`/`"LLM Assessment
  failed: ..."` fallback when the strategy raises.

No changes needed to `tests/test_triage.py` — it does not currently exercise
the LLM path directly (red-flag tests bypass it; non-red-flag paths would
need Ollama/Gemini mocked, which is out of scope for that file today).
