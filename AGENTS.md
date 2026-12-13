# MediAssist AI Agent Instructions

This document provides essential context and conventions for AI agents working on the MediAssist codebase.

## 🏗️ Architecture & Patterns

### Layered Architecture
The project follows a strict three-tier architecture:
`Controller` $\rightarrow$ `Service` $\rightarrow$ `Storage`

- **Controllers (`app/controllers/`)**: Handle HTTP requests, validate input using Pydantic models, and inject database sessions.
- **Services (`app/services/`)**: Contain all business logic. They orchestrate storage calls and manage database transactions.
- **Storage (`app/storage.py`)**: Pure data access layer. Performs CRUD operations using SQLAlchemy.

### ACID & Transaction Management
To ensure atomicity and consistency, the project uses a **Session Passing** pattern:
1. **Injection**: Controllers obtain a session via `db: Session = Depends(get_db)`.
2. **Propagation**: The session is passed as an optional argument `db=None` through the service layer down to the storage layer.
3. **Commit**: The **Service Layer** is responsible for calling `db.commit()` after all related storage operations are complete.
4. **Rollback**: Services should wrap transactional logic in `try...except` blocks and call `db.rollback()` on failure.

### LLM Integration
- **Providers**: Ollama, Gemini and Anthropic strategies live in `app/services/llm/`; `LLM_PROVIDER` selects one.
- **Output**: Each strategy returns a validated `TriageAssessment` using structured output. No manual JSON parsing.
- **Errors**: Strategies let exceptions propagate; `assess_symptoms_llm()` is the single error boundary and raises `LLMUnavailableError`, which `POST /triage` returns as 503 (or 504 on timeout) without storing a report.

## 🛠️ Development Workflow

### Running the Application
- **Server**: `uvicorn main:app --reload`
- **Environment**: Ensure the virtual environment is active (`source venv/bin/activate`).

### Testing & Scripts
- **Test Suite**: Use `pytest`.
- **Python Path**: When running scripts from `scratch/` or `tests/`, you must set the `PYTHONPATH` to the project root:
  `export PYTHONPATH=$PYTHONPATH:. && python scratch/your_script.py`

### Logging
- Use the centralized logging system. Avoid `print()` in favor of `logger.info()`, `logger.debug()`, and `logger.error(..., exc_info=True)`.

## 🚩 Common Pitfalls
- **Session Leaks**: Do not open new sessions inside storage functions if a session was passed from the service layer.
- **LLM Output**: Don't hand-parse model text; use structured output with `TriageAssessment`.
- **Implicit Returns**: Ensure all utility functions (especially JSON parsers) have explicit return statements for all paths to avoid returning `None`.
