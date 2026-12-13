"""
Controller layer for triage-related endpoints.
This layer handles HTTP requests and delegates to service layer.

Endpoints are plain `def` so FastAPI runs them in a thread pool: a slow LLM call
must not hold up other requests.
"""

import logging

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.controllers.auth import require_api_key
from app.db import get_db
from app.models.triage import SymptomSubmission, Report, EscalationRequest
from app.services.llm_triage_service import LLMUnavailableError
from app.services.report_service import get_latest_report
from app.services.triage_service import (
    discharge_patient,
    escalate_patient_to_emergency,
    process_triage_submission,
)

logger = logging.getLogger(__name__) # Gets a logger named after the current module

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.post("/triage", response_model=Report)
def submit_triage(symptom_submission: SymptomSubmission, db: Session = Depends(get_db)):
    """
    Submit patient symptoms and return triage report.
    Corresponds to POST /triage endpoint.
    """
    try:
        logger.info(f"Processing triage for patient: {symptom_submission.patient_id}")
        return process_triage_submission(symptom_submission, db=db)
    except LLMUnavailableError as e:
        # 504 when the model did not answer in time, 503 when it is down or misconfigured.
        status_code = 504 if e.timed_out else 503
        raise HTTPException(
            status_code=status_code,
            detail=f"{e} No triage was recorded. Retry shortly, or have a clinician assess the patient.",
            headers={"Retry-After": "30"},
        )
    except Exception as e:
        logger.error(f"Triage failed for {symptom_submission.patient_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Triage failed. See server logs.")


@router.get("/report/{patient_id}", response_model=Report)
def get_triage_report(patient_id: str, db: Session = Depends(get_db)):
    """
    Retrieve full triage report by patient ID.
    Corresponds to GET /report/{patient_id} endpoint.
    """
    try:
        logger.info(f"Retrieving triage report for patient: {patient_id}")
        report = get_latest_report(patient_id, db=db)
        if report is None:
            raise HTTPException(status_code=404, detail=f"No structured reports found for patient {patient_id}")
        return report
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to retrieve triage report for {patient_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not retrieve the report. See server logs.")


@router.post("/escalate/{patient_id}")
def escalate_patient(patient_id: str, escalation_request: EscalationRequest, db: Session = Depends(get_db)):
    """
    Manually escalate a patient to EMERGENCY level.
    Corresponds to POST /escalate/{patient_id} endpoint.
    """
    try:
        logger.info(f"Escalation requested for patient: {patient_id} by {escalation_request.requested_by}")
        report, structured = escalate_patient_to_emergency(patient_id, escalation_request, db=db)
        return {
            "message": f"Patient {patient_id} has been escalated to EMERGENCY level",
            "report_id": report.report_id,
            "triage_level": report.triage_level,
            "matched_departement": structured.matched_departement,
            "recommended_action": structured.recommended_action,
        }
    except Exception as e:
        logger.error(f"Failed to escalate patient {patient_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Escalation failed. See server logs.")


@router.post("/discharge/{patient_id}")
def discharge(patient_id: str, db: Session = Depends(get_db)):
    """Release the department slot held by a patient."""
    try:
        released = discharge_patient(patient_id, db=db)
    except Exception as e:
        logger.error(f"Failed to discharge patient {patient_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Discharge failed. See server logs.")
    if not released:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} holds no department slot")
    logger.info(f"Discharged patient: {patient_id}")
    return {"message": f"Patient {patient_id} has been discharged", "slots_released": released}
