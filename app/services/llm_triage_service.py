import requests
from typing import Tuple
from app.models.triage import SymptomSubmission
from app.config import OLLAMA_URL, MODEL_NAME
from app.utilities.json_utils import json_from_llm

def assess_symptoms_llm(submission: SymptomSubmission) -> Tuple[str, float, str]:
    """
    Assess patient symptoms using LLM and return triage level, confidence score, and reasoning.

    Returns:
        Tuple[triage_level, confidence_score, reasoning]
    """
    prompt = f"""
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

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "format": "json"
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()

        result = response.json()
        response_text = result.get("response", "{}")
        # data = json.loads(response_text)
        data = json_from_llm(response_text)

        print(f"LLM Response: {data}")  # Debug log for LLM response

        return (
            data.get("triage_level", "STANDARD"),
            float(data.get("confidence_score", 0.0)),
            data.get("reasoning", "No reasoning provided by LLM.")
        )
    except Exception as e:
        # Fallback to STANDARD if LLM fails
        return ("STANDARD", 0.0, f"LLM Assessment failed: {str(e)}")
