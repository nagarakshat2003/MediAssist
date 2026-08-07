"""
Controller layer for triage-related endpoints.
This layer handles HTTP requests and delegates to service layer.
"""

from fastapi import APIRouter, HTTPException, Depends
from app.models.triage import SymptomSubmission, Report, EscalationRequest
from app.services.report_service import get_latest_report
from app.services.triage_service import (
    process_triage_submission,
    escalate_patient_to_emergency
)
from app.db import get_db
from sqlalchemy.orm import Session
import logging

logger = logging.getLogger(__name__) # Gets a logger named after the current module

router = APIRouter()


@router.post("/triage", response_model=Report)
async def submit_triage(symptom_submission: SymptomSubmission, db: Session = Depends(get_db)):
    """
    Submit patient symptoms and return triage report.
    Corresponds to POST /triage endpoint.
    """
    try:
        logger.info(f"Processing triage for patient: {symptom_submission.patient_id}")
        report = process_triage_submission(symptom_submission, db=db)
        return report
    except Exception as e:
        # In a real application, you might want to log the error
        logger.error(f"Triage failed for {symptom_submission.patient_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/report/{patient_id}", response_model=Report)
async def get_triage_report(patient_id: str, db: Session = Depends(get_db)):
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
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/escalate/{patient_id}")
async def escalate_patient(patient_id: str, escalation_request: EscalationRequest, db: Session = Depends(get_db)):
    """
    Manually escalate a patient to EMERGENCY level.
    Corresponds to POST /escalate/{patient_id} endpoint.
    """
    try:
        logger.info(f"Escalation requested for patient: {patient_id} by {escalation_request.requested_by}")
        report = escalate_patient_to_emergency(patient_id, escalation_request, db=db)
        return {
            "message": f"Patient {patient_id} has been escalated to EMERGENCY level",
            "report_id": report.report_id,
            "triage_level": report.triage_level
        }
    except Exception as e:
        logger.error(f"Failed to escalate patient {patient_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))