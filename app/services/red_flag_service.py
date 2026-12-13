from typing import Optional, Tuple
from app.models.triage import SymptomSubmission

def detect_red_flags(submission: SymptomSubmission) -> Optional[Tuple[str, str, str]]:
    """
    Check for hard-coded red-flag indicators in patient symptoms.
    Returns (triage_level, flag, reasoning) if a red flag is detected, otherwise None.
    """
    symptoms_lower = submission.symptoms.lower()

    # (a) Chest pain + shortness of breath -> EMERGENCY + CARDIAC_EVENT_RISK
    if "chest pain" in symptoms_lower and "shortness of breath" in symptoms_lower:
        return ("EMERGENCY", "CARDIAC_EVENT_RISK", "Detected combined symptoms of chest pain and shortness of breath.")

    # (b) FAST stroke indicators (face drooping / arm weakness / speech difficulty)
    stroke_indicators = ["face drooping", "arm weakness", "speech difficulty"]
    if any(indicator in symptoms_lower for indicator in stroke_indicators):
        return ("EMERGENCY", "STROKE_RISK", "Detected stroke indicators (FAST).")

    # (c) Pediatric patient (age < 12) with reported fever > 39C
    # Note: This assumes fever is mentioned as 'fever > 39' or 'fever 39' in symptoms text
    if submission.age < 12:
        if "fever" in symptoms_lower and any(temp in symptoms_lower for temp in ["39", "40", "41", "42"]):
            return ("URGENT", "PEDIATRIC_HIGH_FEVER", "Pediatric patient with high fever (>39C).")

    return None
