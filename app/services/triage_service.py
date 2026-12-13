"""
Service layer for triage-related operations.
This layer contains the business logic for handling triage operations.
"""

from typing import Optional

from sqlalchemy.orm import Session

from app.models.triage import SymptomSubmission, TriageReport, EscalationRequest, Report
from app.services.department_service import (
    ADULT_AGE,
    match_department_for_triage_level,
    release_patient_slots,
)
from app.services.llm_triage_service import assess_symptoms_llm
from app.services.red_flag_service import detect_red_flags
from app.storage import get_latest_structured_report, save_triage_report, save_structured_report

MANUAL_ESCALATION = "MANUAL_ESCALATION"


def _recommended_action(triage_level: str, has_department: bool) -> str:
    if triage_level == "SELF_CARE":
        return "Follow self-care guidance and contact a provider if symptoms worsen."
    if triage_level == "EMERGENCY":
        if has_department:
            return "Proceed to the assigned department immediately."
        return "No department slot is available. Seek emergency care immediately and alert clinical staff."
    if triage_level == "URGENT":
        if has_department:
            return "Seek care at the assigned department as soon as possible."
        return "No department slot is available. Alert clinical staff or seek urgent care elsewhere."
    if has_department:
        return "Schedule an appointment with the assigned department."
    return "No department slot is currently available. Contact the clinic to arrange an appointment."


def _estimated_wait(triage_level: str, has_department: bool) -> Optional[int]:
    """None means no estimate can be given."""
    if not has_department and triage_level != "SELF_CARE":
        return None
    return {"EMERGENCY": 5, "URGENT": 20, "STANDARD": 60}.get(triage_level, 120)


def _assign_and_save(
    report: TriageReport, red_flags: list[str], is_child: bool, db: Session
) -> Report:
    """Reserve a department and persist both report records. Does not commit."""
    department, capacity_flag = match_department_for_triage_level(
        report.triage_level, report.patient_id, is_child, db
    )
    if department is None:
        report.reasoning = report.reasoning.strip() + " No department is currently available for this triage level."
    else:
        report.department_id = department.department_id
        report.department_name = department.name
        report.reasoning = report.reasoning.strip() + f" Assigned to {department.name}."

    has_department = department is not None
    structured_report = Report(
        patient_id=report.patient_id,
        triage_level=report.triage_level,
        confidence_score=report.confidence_score,
        red_flags=red_flags,
        matched_departement=report.department_name,
        recommended_action=_recommended_action(report.triage_level, has_department),
        estimated_wait_minutes=_estimated_wait(report.triage_level, has_department),
        capacity_flag=capacity_flag,
    )
    save_triage_report(report, db=db)
    save_structured_report(structured_report, db=db)
    return structured_report


def process_triage_submission(submission: SymptomSubmission, db: Session) -> Report:
    """Assess a symptom submission and generate a structured triage report."""
    red_flags: list[str] = []

    # 1. Check for red flags first (Safety Override). The LLM runs before any database
    #    write, so no write lock is held while waiting for it.
    red_flag_result = detect_red_flags(submission)
    if red_flag_result:
        triage_level, flag, reasoning = red_flag_result
        red_flags = [flag]
        confidence = 1.0
    else:
        # 2. Fallback to LLM assessment. Raises LLMUnavailableError if the model cannot
        #    assess; nothing has been written yet, so no report or slot is left behind.
        result = assess_symptoms_llm(submission)
        triage_level, confidence, reasoning = result.triage_level, result.confidence_score, result.reasoning
        flag = None

    report = TriageReport(
        patient_id=submission.patient_id,
        triage_level=triage_level,
        confidence_score=confidence,
        reasoning=reasoning,
        flag=flag,
    )
    try:
        structured_report = _assign_and_save(report, red_flags, submission.age < ADULT_AGE, db)
        db.commit()
    except Exception:
        db.rollback()
        raise
    return structured_report


def escalate_patient_to_emergency(
    patient_id: str, escalation_request: EscalationRequest, db: Session
) -> tuple[TriageReport, Report]:
    """Escalate a patient to EMERGENCY and make it the patient's current report."""
    previous = get_latest_structured_report(patient_id, db=db)
    red_flags = list(previous.red_flags) if previous else []
    if MANUAL_ESCALATION not in red_flags:
        red_flags.append(MANUAL_ESCALATION)
    # Age is not stored; a patient previously sent to Pediatrics is still a child.
    is_child = previous is not None and previous.matched_departement == "Pediatrics"

    report = TriageReport(
        patient_id=patient_id,
        triage_level="EMERGENCY",
        confidence_score=1.0,
        reasoning=(
            f"Manual escalation requested by {escalation_request.requested_by}. "
            f"Reason: {escalation_request.reason}"
        ),
        flag=MANUAL_ESCALATION,
    )
    try:
        structured_report = _assign_and_save(report, red_flags, is_child, db)
        db.commit()
    except Exception:
        db.rollback()
        raise
    return report, structured_report


def discharge_patient(patient_id: str, db: Session) -> int:
    """Release the patient's department slot. Returns the number of slots released."""
    try:
        released = release_patient_slots(patient_id, db)
        db.commit()
    except Exception:
        db.rollback()
        raise
    return released
