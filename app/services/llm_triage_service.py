import logging
from typing import Tuple

from app.models.triage import SymptomSubmission
from app.services.llm.factory import get_llm_strategy

logger = logging.getLogger(__name__)


def assess_symptoms_llm(submission: SymptomSubmission) -> Tuple[str, float, str]:
    """
    Assess patient symptoms using the configured LLM strategy and return
    triage level, confidence score, and reasoning.

    Returns:
        Tuple[triage_level, confidence_score, reasoning]
    """
    try:
        strategy = get_llm_strategy()
        assessment = strategy.assess(submission)
        return assessment.triage_level, assessment.confidence_score, assessment.reasoning
    except Exception as e:
        logger.error("LLM assessment failed", exc_info=True)
        # Fallback to STANDARD if LLM fails
        return ("STANDARD", 0.0, f"LLM Assessment failed: {str(e)}")
