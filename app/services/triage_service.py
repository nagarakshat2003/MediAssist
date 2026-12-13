"""
Service layer for triage-related operations.
This layer contains the business logic for handling triage operations.
"""

from typing import Optional
from app.models.triage import SymptomSubmission, TriageReport, EscalationRequest, Report
from app.services.department_service import match_department_for_triage_level
from app.storage import save_triage_report, save_structured_report, get_latest_triage_report as load_latest_triage_report


def _recommended_action(triage_level: str) -> str:
    if triage_level == "EMERGENCY":
        return "Proceed to the assigned department immediately."
    if triage_level == "URGENT":
        return "Seek care at the assigned department as soon as possible."
    if triage_level == "STANDARD":
        return "Schedule an appointment with the assigned department."
    return "Follow self-care guidance and contact a provider if symptoms worsen."


def _estimated_wait(triage_level: str) -> int:
    if triage_level == "EMERGENCY":
        return 5
    if triage_level == "URGENT":
        return 20
    if triage_level == "STANDARD":
        return 60
    return 120


def _assign_department(report: TriageReport) -> tuple[Optional[str], str]:
    department, capacity_flag = match_department_for_triage_level(report.triage_level)
    if department is None:
        report.reasoning = (
            report.reasoning.strip() + " No department is currently available for this triage level."
        )
        return None, capacity_flag

    report.department_id = department.department_id
    report.department_name = department.name
    report.reasoning = (
        report.reasoning.strip() + f" Assigned to {department.name}."
    )
    return department.name, capacity_flag


def process_triage_submission(submission: SymptomSubmission, db=None) -> Report:
    """
    Process a symptom submission and generate a structured triage report.

    Args:
        submission: SymptomSubmission object containing patient symptoms
        db: Optional database session for transaction management

    Returns:
        Report: The structured triage report for frontend and database storage
    """
    from app.services.red_flag_service import detect_red_flags
    from app.services.llm_triage_service import assess_symptoms_llm

    red_flags: list[str] = []
    report: TriageReport

    # 1. Check for red flags first (Safety Override)
    red_flag_result = detect_red_flags(submission)
    if red_flag_result:
        triage_level, flag, reasoning = red_flag_result
        red_flags = [flag]
        report = TriageReport(
            patient_id=submission.patient_id,
            triage_level=triage_level,
            confidence_score=1.0,
            reasoning=reasoning,
            flag=flag
        )
    else:
        # 2. Fallback to LLM assessment
        triage_level, confidence, reasoning = assess_symptoms_llm(submission)
        report = TriageReport(
            patient_id=submission.patient_id,
            triage_level=triage_level,
            confidence_score=confidence,
            reasoning=reasoning
        )

    matched_department, capacity_flag = _assign_department(report)
    save_triage_report(report, db=db)

    structured_report = Report(
        patient_id=report.patient_id,
        triage_level=report.triage_level,
        confidence_score=report.confidence_score,
        red_flags=red_flags,
        matched_departement=matched_department,
        recommended_action=_recommended_action(report.triage_level),
        estimated_wait_minutes=_estimated_wait(report.triage_level),
        capacity_flag=capacity_flag,
    )

    save_structured_report(structured_report, db=db)
    
    if db is not None:
        db.commit()
    
    return structured_report



def get_latest_triage_report(patient_id: str) -> Optional[TriageReport]:
    """
    Retrieve the latest triage report for a given patient.

    Args:
        patient_id: ID of the patient

    Returns:
        TriageReport or None: The latest triage report if found, otherwise None
    """
    return load_latest_triage_report(patient_id)


def escalate_patient_to_emergency(
    patient_id: str,
    escalation_request: EscalationRequest,
    db=None
) -> TriageReport:
    """
    Escalate a patient to emergency level and create an emergency report.

    Args:
        patient_id: ID of the patient to escalate
        escalation_request: EscalationRequest containing optional notes
        db: Optional database session for transaction management

    Returns:
        TriageReport: The emergency triage report created
    """
    report = TriageReport(
        patient_id=patient_id,
        triage_level="EMERGENCY",
        confidence_score=1.0,
        reasoning=(
            f"Manual escalation requested by {escalation_request.requested_by}. "
            f"Reason: {escalation_request.reason}"
        ),
        flag="MANUAL_ESCALATION"
    )
    saved_report = save_triage_report(report, db=db)

    if db is not None:
        db.commit()

    return saved_report