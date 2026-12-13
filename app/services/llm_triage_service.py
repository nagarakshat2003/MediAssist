import logging
from typing import NamedTuple

import anthropic
import httpx

from app.models.triage import SymptomSubmission
from app.services.llm.factory import get_llm_strategy

logger = logging.getLogger(__name__)

_TIMEOUT_ERRORS = (TimeoutError, httpx.TimeoutException, anthropic.APITimeoutError)


class LLMUnavailableError(Exception):
    """The triage model could not produce an assessment (down, misconfigured or not responding)."""

    def __init__(self, message: str, timed_out: bool = False):
        super().__init__(message)
        self.timed_out = timed_out


class LLMResult(NamedTuple):
    triage_level: str
    confidence_score: float
    reasoning: str


def _is_timeout(error: BaseException) -> bool:
    """True if the error, or any exception it was raised from, is a timeout."""
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, _TIMEOUT_ERRORS):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


def assess_symptoms_llm(submission: SymptomSubmission) -> LLMResult:
    """
    Assess patient symptoms using the configured LLM strategy.

    This is the single error boundary for all strategies: any failure is raised
    as LLMUnavailableError, so no guessed triage level is ever reported.
    """
    try:
        assessment = get_llm_strategy().assess(submission)
    except Exception as e:
        logger.error("LLM assessment failed", exc_info=True)
        timed_out = _is_timeout(e)
        reason = "did not respond in time" if timed_out else "is unavailable"
        raise LLMUnavailableError(f"The triage model {reason}.", timed_out=timed_out) from e
    return LLMResult(assessment.triage_level, assessment.confidence_score, assessment.reasoning)
