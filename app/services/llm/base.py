from abc import ABC, abstractmethod

from pydantic import BaseModel

from app.models.triage import SymptomSubmission


class TriageAssessment(BaseModel):
    triage_level: str
    confidence_score: float
    reasoning: str


class LLMTriageStrategy(ABC):
    @abstractmethod
    def assess(self, submission: SymptomSubmission) -> TriageAssessment:
        raise NotImplementedError


def build_triage_prompt(submission: SymptomSubmission) -> str:
    return f"""
    You are a medical triage assistant. Assess the following patient symptoms and provide a triage level.

    Patient Information:
    - Age: {submission.age}
    - Gender: {submission.gender}
    - Symptoms: {submission.symptoms}
    - Medical History: {submission.medical_history or 'None provided'}

    Triage Levels:
    - EMERGENCY: Immediate life-threatening condition.
    - URGENT: Requires prompt medical attention (within hours).
    - STANDARD: Non-urgent, can be scheduled.
    - SELF_CARE: Minor symptoms that can be managed at home.

    Return the result strictly in JSON format with the following keys:
    - triage_level: (One of EMERGENCY, URGENT, STANDARD, SELF_CARE)
    - confidence_score: (A float between 0.0 and 1.0)
    - reasoning: (A brief natural-language explanation)
    """
