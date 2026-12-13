"""
Deterministic safety override. Matching is keyword based and deliberately leans
towards flagging; the wording lists should be reviewed by a clinician.
"""

import re
from typing import Optional, Tuple

from app.models.triage import SymptomSubmission

# A negator directly before a symptom ("no arm weakness", "denies any chest pain").
_NEGATION = re.compile(
    r"\b(?:no|not|without|denies|denied|denying)\s+"
    r"(?:(?:any|signs? of|history of|new|sudden|current)\s+)*$"
)

_CHEST_PAIN = [
    r"\bchest (?:pains?|pressure|tightness|discomfort)\b",
    r"\bpain in (?:my|the|his|her|their) chest\b",
    r"\bchest (?:hurts|is hurting|is tight|feels tight)\b",
    r"\bcrushing\b[^.;,]{0,30}\bchest\b",
]

_BREATHING = [
    r"\bshort(?:ness)? of breath\b",
    r"\b(?:can't|cant|cannot|can not|couldn't|could not|unable to|not able to) breathe?\b",
    r"\b(?:difficulty|trouble|struggling|hard)(?: to| in)? breath(?:e|ing)\b",
    r"\bbreathless(?:ness)?\b",
]

_STROKE = [
    r"\bfac(?:e|ial)\b[^.;,]{0,15}\bdroop",
    r"\bdroop\w*\b[^.;,]{0,10}\bface\b",
    r"\barm weakness\b",
    r"\bweak(?:ness)? (?:in|of) (?:(?:my|the|his|her|their|one) )?(?:(?:left|right) )?arm\b",
    r"\barm (?:is |feels |has gone )?(?:suddenly )?weak\b",
    r"\bweak (?:left |right )?arm\b",
    r"\bspeech (?:difficulty|difficulties|is slurred)\b",
    r"\bslurr(?:ed|ing)\b",
    r"\b(?:difficulty|trouble) speaking\b",
]

_FEVER = [r"\bfever(?:ish)?\b", r"\btemperature\b", r"\btemp\b", r"\bpyrexia\b"]

# A number that is not a duration, age, weight or similar.
_TEMPERATURE_NUMBER = re.compile(
    r"(?<![\d.,])(\d{2,3}(?:[.,]\d+)?)(?!\d|[.,]\d)"
    r"(?!\s*-?\s*(?:min|hour|hr|day|week|month|year|yr|sec|kg|kilo|lb|pound|cm|bpm|%))"
)


def _mentions(text: str, patterns: list[str]) -> bool:
    """True if any pattern appears at least once without being negated."""
    return any(
        not _NEGATION.search(text[: match.start()])
        for pattern in patterns
        for match in re.finditer(pattern, text)
    )


def _has_high_temperature(text: str) -> bool:
    """39C or higher, written in Celsius or Fahrenheit."""
    for match in _TEMPERATURE_NUMBER.finditer(text):
        value = float(match.group(1).replace(",", "."))
        if 39 <= value <= 45 or 102.2 <= value <= 113:
            return True
    return False


def detect_red_flags(submission: SymptomSubmission) -> Optional[Tuple[str, str, str]]:
    """
    Check for hard-coded red-flag indicators in patient symptoms.
    Returns (triage_level, flag, reasoning) if a red flag is detected, otherwise None.
    """
    text = submission.symptoms.lower().replace("’", "'")

    # (a) Chest pain + breathing difficulty -> EMERGENCY
    if _mentions(text, _CHEST_PAIN) and _mentions(text, _BREATHING):
        return ("EMERGENCY", "CARDIAC_EVENT_RISK", "Detected combined symptoms of chest pain and shortness of breath.")

    # (b) FAST stroke indicators (face drooping / arm weakness / speech difficulty)
    if _mentions(text, _STROKE):
        return ("EMERGENCY", "STROKE_RISK", "Detected stroke indicators (FAST).")

    # (c) Pediatric patient (age < 12) with a reported fever of 39C or higher
    if submission.age < 12 and _mentions(text, _FEVER) and _has_high_temperature(text):
        return ("URGENT", "PEDIATRIC_HIGH_FEVER", "Pediatric patient with high fever (39C / 102.2F or higher).")

    return None
