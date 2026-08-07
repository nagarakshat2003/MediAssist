from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import uuid

class SymptomSubmission(BaseModel):
    patient_id: str
    symptoms: str
    age: int
    gender: str
    medical_history: Optional[str] = None

class TriageReport(BaseModel):
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str
    triage_level: str  # EMERGENCY, URGENT, STANDARD, SELF_CARE
    confidence_score: float
    reasoning: str
    flag: Optional[str] = None
    department_id: Optional[str] = None
    department_name: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

class Report(BaseModel):
    patient_id: str
    triage_level: str
    confidence_score: float
    red_flags: list[str] = Field(default_factory=list)
    matched_departement: Optional[str] = None
    recommended_action: Optional[str] = None
    estimated_wait_minutes: Optional[int] = None
    capacity_flag: Optional[str] = None

class EscalationRequest(BaseModel):
    reason: str
    requested_by: str
