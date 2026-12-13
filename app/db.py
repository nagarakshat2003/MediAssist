from datetime import datetime

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, JSON
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()


class TriageReportDB(Base):
    __tablename__ = "triage_reports"

    id = Column(Integer, primary_key=True, index=True)
    report_id = Column(String(64), unique=True, index=True, nullable=False)
    patient_id = Column(String(64), index=True, nullable=False)
    triage_level = Column(String(32), nullable=False)
    confidence_score = Column(Float, nullable=False)
    reasoning = Column(Text, nullable=False)
    flag = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class DepartmentDB(Base):
    __tablename__ = "departments"

    id = Column(Integer, primary_key=True, index=True)
    department_id = Column(String(16), unique=True, nullable=False)
    name = Column(String(128), nullable=False)
    specialty = Column(String(128), nullable=False)
    available_slots = Column(Integer, nullable=False, default=0)
    accepts_triage_levels = Column(JSON, nullable=False)
    contact_ext = Column(String(16), nullable=False)
    hours = Column(String(32), nullable=False)


class ReportDB(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(String(64), index=True, nullable=False)
    triage_level = Column(String(32), nullable=False)
    confidence_score = Column(Float, nullable=False)
    red_flags = Column(JSON, nullable=False)
    matched_departement = Column(String(128), nullable=True)
    recommended_action = Column(String(256), nullable=True)
    estimated_wait_minutes = Column(Integer, nullable=True)
    capacity_flag = Column(String(32), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class SlotReservationDB(Base):
    """A department slot held by a patient until released_at is set."""

    __tablename__ = "slot_reservations"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(String(64), index=True, nullable=False)
    department_id = Column(String(16), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    released_at = Column(DateTime, nullable=True)


def _seed_departments() -> None:
    departments = [
        {
            "department_id": "DEPT-001",
            "name": "Emergency Department",
            "specialty": "Emergency Medicine",
            "available_slots": 3,
            "accepts_triage_levels": ["EMERGENCY", "URGENT"],
            "contact_ext": "911",
            "hours": "24/7",
        },
        {
            "department_id": "DEPT-002",
            "name": "Cardiology",
            "specialty": "Cardiovascular",
            "available_slots": 1,
            "accepts_triage_levels": ["EMERGENCY", "URGENT"],
            "contact_ext": "204",
            "hours": "24/7",
        },
        {
            "department_id": "DEPT-003",
            "name": "General Practice",
            "specialty": "Primary Care",
            "available_slots": 5,
            "accepts_triage_levels": ["STANDARD", "SELF_CARE"],
            "contact_ext": "101",
            "hours": "08:00-20:00",
        },
        {
            "department_id": "DEPT-004",
            "name": "Pediatrics",
            "specialty": "Child Health",
            "available_slots": 2,
            "accepts_triage_levels": ["EMERGENCY", "URGENT", "STANDARD"],
            "contact_ext": "305",
            "hours": "24/7",
        },
        {
            "department_id": "DEPT-005",
            "name": "Mental Health Unit",
            "specialty": "Psychiatry & Counselling",
            "available_slots": 0,
            "accepts_triage_levels": ["URGENT", "STANDARD"],
            "contact_ext": "408",
            "hours": "09:00-21:00",
        },
    ]

    db = SessionLocal()
    try:
        existing = db.query(DepartmentDB).count()
        if existing == 0:
            for dept in departments:
                db.add(DepartmentDB(**dept))
            db.commit()
    finally:
        db.close()


def init_db() -> None:
    """Initialize the database tables."""
    Base.metadata.create_all(bind=engine)
    _seed_departments()


def get_db():
    """Dependency for FastAPI to provide a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
