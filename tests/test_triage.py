import os
from unittest.mock import MagicMock, patch
import sqlalchemy
from sqlalchemy.pool import StaticPool

# Monkeypatch create_engine to use StaticPool for SQLite databases.
# This prevents connections from dropping and destroying the in-memory SQLite tables.
original_create_engine = sqlalchemy.create_engine

def mock_create_engine(*args, **kwargs):
    if args and args[0].startswith("sqlite"):
        kwargs["poolclass"] = StaticPool
    return original_create_engine(*args, **kwargs)

sqlalchemy.create_engine = mock_create_engine

# Configure database URL to use an in-memory SQLite DB.
os.environ["DATABASE_URL"] = "sqlite://"

import pytest
from fastapi.testclient import TestClient

from main import app
from app.db import Base, engine, _seed_departments, SessionLocal, DepartmentDB
from app.models.triage import SymptomSubmission
from app.services.llm.base import TriageAssessment

client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_db():
    """Resets the in-memory database before every test case to ensure test isolation."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    _seed_departments()
    yield


def _mock_llm_strategy(mock_get_strategy, triage_level=None, confidence_score=None, reasoning=None, side_effect=None):
    """Configure a patched get_llm_strategy() to return a strategy whose assess() yields
    the given TriageAssessment, or raises side_effect if provided."""
    mock_strategy = MagicMock()
    if side_effect is not None:
        mock_strategy.assess.side_effect = side_effect
    else:
        mock_strategy.assess.return_value = TriageAssessment(
            triage_level=triage_level, confidence_score=confidence_score, reasoning=reasoning
        )
    mock_get_strategy.return_value = mock_strategy
    return mock_strategy


# ==========================================
# 1. TEST RED FLAGS (SAFETY OVERRIDE WORKFLOW)
# ==========================================

def test_triage_red_flag_cardiac():
    """Verify that symptoms of chest pain and shortness of breath trigger a CARDIAC_EVENT_RISK override."""
    payload = {
        "patient_id": "P-CARD-01",
        "symptoms": "I am experiencing severe chest pain and some shortness of breath.",
        "age": 55,
        "gender": "male",
        "medical_history": "hypertension"
    }

    # No LLM call should be made, so we don't mock requests.post here.
    response = client.post("/triage", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["patient_id"] == "P-CARD-01"
    assert data["triage_level"] == "EMERGENCY"
    assert data["confidence_score"] == 1.0
    assert "CARDIAC_EVENT_RISK" in data["red_flags"]
    # Should assign to Emergency Department because it has 3 slots (Emergency/Cardiology)
    assert data["matched_departement"] == "Emergency Department"
    assert data["capacity_flag"] == "HIGH"
    assert data["estimated_wait_minutes"] == 5


def test_triage_red_flag_stroke():
    """Verify that face drooping triggers a STROKE_RISK override."""
    payload = {
        "patient_id": "P-STROKE-01",
        "symptoms": "My husband has sudden face drooping and slurred speech.",
        "age": 70,
        "gender": "male",
    }

    response = client.post("/triage", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["triage_level"] == "EMERGENCY"
    assert data["confidence_score"] == 1.0
    assert "STROKE_RISK" in data["red_flags"]


def test_triage_red_flag_pediatric_fever():
    """Verify that pediatric high fever triggers PEDIATRIC_HIGH_FEVER override."""
    payload = {
        "patient_id": "P-PEDI-01",
        "symptoms": "My daughter has a high fever of 39 C and a runny nose.",
        "age": 5,
        "gender": "female",
    }

    response = client.post("/triage", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["triage_level"] == "URGENT"
    assert data["confidence_score"] == 1.0
    assert "PEDIATRIC_HIGH_FEVER" in data["red_flags"]
    # Should map to Emergency Department because it has more available slots (3) than Pediatrics (2)
    assert data["matched_departement"] == "Emergency Department"
    assert data["capacity_flag"] == "HIGH"


# ==========================================
# 2. TEST LLM EVALUATION WORKFLOW (SUCCESS & FAILURE)
# ==========================================

@patch("app.services.llm_triage_service.get_llm_strategy")
def test_triage_llm_success(mock_get_strategy):
    """Verify that normal symptoms bypass red flags and invoke the LLM successfully."""
    # Mock LLM returning a STANDARD response
    _mock_llm_strategy(
        mock_get_strategy,
        triage_level="STANDARD",
        confidence_score=0.85,
        reasoning="Mild cough and sore throat with no high fever or distress.",
    )

    payload = {
        "patient_id": "P-LLM-OK",
        "symptoms": "I have had a mild sore throat for 2 days.",
        "age": 28,
        "gender": "female"
    }

    response = client.post("/triage", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["triage_level"] == "STANDARD"
    assert data["confidence_score"] == 0.85
    assert not data["red_flags"]
    assert data["matched_departement"] == "General Practice"
    assert data["estimated_wait_minutes"] == 60


@patch("app.services.llm_triage_service.get_llm_strategy")
def test_triage_llm_failure_fallback(mock_get_strategy):
    """Verify that an LLM failure is caught and falls back to a STANDARD triage level."""
    # Mock LLM API raising a connection error
    _mock_llm_strategy(mock_get_strategy, side_effect=Exception("Ollama is not running"))

    payload = {
        "patient_id": "P-LLM-FAIL",
        "symptoms": "I have mild allergies.",
        "age": 30,
        "gender": "female"
    }

    response = client.post("/triage", json=payload)
    assert response.status_code == 200  # Endpoint should succeed by falling back
    
    data = response.json()
    assert data["triage_level"] == "STANDARD"  # Default fallback level
    assert data["confidence_score"] == 0.0
    assert not data["red_flags"]
    assert data["matched_departement"] == "General Practice"


# ==========================================
# 3. TEST DEPARTMENT ALLOCATION & CAPACITY
# ==========================================

@patch("app.services.llm_triage_service.get_llm_strategy")
def test_department_capacity_selection(mock_get_strategy):
    """Verify that department matching prefers departments with more slots, and handles capacity flags."""
    # We want to trigger URGENT.
    # Emergency Department (accepts URGENT) has 3 slots.
    # Cardiology (accepts URGENT) has 1 slot.
    # Pediatrics (accepts URGENT) has 2 slots.
    # General Practice (accepts URGENT) does not accept it.

    # 1st Submission: Emergency Department has the most slots (3), should be chosen.
    _mock_llm_strategy(
        mock_get_strategy,
        triage_level="URGENT",
        confidence_score=0.9,
        reasoning="Urgent chest discomfort.",
    )

    payload1 = {"patient_id": "P1", "symptoms": "Chest pain only.", "age": 35, "gender": "male"}
    res1 = client.post("/triage", json=payload1).json()
    assert res1["matched_departement"] == "Emergency Department"
    assert res1["capacity_flag"] == "HIGH"  # slots_before = 3

    # Now Emergency Department has 2 slots remaining.
    # Pediatrics has 2 slots remaining.
    # Cardiology has 1 slot remaining.
    # A tie between Emergency Department & Pediatrics!
    # Sorted by (-available_slots, name):
    # Emergency Department ("Emergency Department") vs Pediatrics ("Pediatrics")
    # "Emergency Department" comes alphabetically before "Pediatrics".
    payload2 = {"patient_id": "P2", "symptoms": "Chest pain only.", "age": 35, "gender": "male"}
    res2 = client.post("/triage", json=payload2).json()
    assert res2["matched_departement"] == "Emergency Department"
    assert res2["capacity_flag"] == "MEDIUM"  # slots_before = 2

    # Now Emergency Department has 1 slot remaining.
    # Pediatrics has 2 slots remaining.
    # Cardiology has 1 slot remaining.
    # Pediatrics now has the most slots (2), so it must be selected!
    payload3 = {"patient_id": "P3", "symptoms": "Chest pain only.", "age": 35, "gender": "male"}
    res3 = client.post("/triage", json=payload3).json()
    assert res3["matched_departement"] == "Pediatrics"
    assert res3["capacity_flag"] == "MEDIUM"  # slots_before = 2


@patch("app.services.llm_triage_service.get_llm_strategy")
def test_department_out_of_capacity(mock_get_strategy):
    """Verify that when no slot is available, NO_CAPACITY is returned."""
    db = SessionLocal()
    try:
        # Deplete all available slots for departments
        for dept in db.query(DepartmentDB).all():
            dept.available_slots = 0
        db.commit()
    finally:
        db.close()

    _mock_llm_strategy(
        mock_get_strategy,
        triage_level="STANDARD",
        confidence_score=0.8,
        reasoning="Standard fever.",
    )

    payload = {"patient_id": "P-FULL", "symptoms": "Fever.", "age": 25, "gender": "male"}
    response = client.post("/triage", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["matched_departement"] is None
    assert data["capacity_flag"] == "NO_CAPACITY"


# ==========================================
# 4. TEST RETRIEVING REPORTS & ESCALATION
# ==========================================

@patch("app.services.llm_triage_service.get_llm_strategy")
def test_get_report_endpoints(mock_get_strategy):
    """Verify report retrieval for valid and invalid patients."""
    # Retrieve non-existent report -> 404
    response = client.get("/report/P-NONEXISTENT")
    assert response.status_code == 404
    assert response.json()["detail"] == "No structured reports found for patient P-NONEXISTENT"

    # Submit a report
    _mock_llm_strategy(
        mock_get_strategy,
        triage_level="STANDARD",
        confidence_score=0.95,
        reasoning="Normal.",
    )
    payload = {"patient_id": "P-TEST", "symptoms": "Cough.", "age": 25, "gender": "male"}
    client.post("/triage", json=payload)

    # Retrieve report -> 200
    response = client.get("/report/P-TEST")
    assert response.status_code == 200
    assert response.json()["patient_id"] == "P-TEST"
    assert response.json()["triage_level"] == "STANDARD"


def test_escalate_patient():
    """Verify manual emergency escalation overrides and registers reports."""
    escalate_payload = {
        "reason": "Vitals dropped drastically in reception area.",
        "requested_by": "Nurse Kelly"
    }

    response = client.post("/escalate/P-ESC-01", json=escalate_payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "escalated to EMERGENCY level" in data["message"]
    assert data["triage_level"] == "EMERGENCY"
    assert "report_id" in data
