from typing import Optional

from app.db import SessionLocal, TriageReportDB, ReportDB, DepartmentDB, SlotReservationDB, init_db
from app.models.triage import TriageReport, Report

# Initialize the database when the storage module is imported.
init_db()


def _open_session():
    return SessionLocal()


def save_triage_report(report: TriageReport, db=None) -> TriageReport:
    session = db or _open_session()
    try:
        db_report = TriageReportDB(
            report_id=report.report_id,
            patient_id=report.patient_id,
            triage_level=report.triage_level,
            confidence_score=report.confidence_score,
            reasoning=report.reasoning,
            flag=report.flag,
            created_at=report.created_at,
        )
        session.add(db_report)
        if db is None:
            session.commit()
        else:
            session.flush()
        session.refresh(db_report)
        return TriageReport(
            report_id=db_report.report_id,
            patient_id=db_report.patient_id,
            triage_level=db_report.triage_level,
            confidence_score=db_report.confidence_score,
            reasoning=db_report.reasoning,
            flag=db_report.flag,
            created_at=db_report.created_at,
        )
    finally:
        if db is None:
            session.close()


def save_structured_report(report: Report, db=None) -> Report:
    session = db or _open_session()
    try:
        db_report = ReportDB(
            patient_id=report.patient_id,
            triage_level=report.triage_level,
            confidence_score=report.confidence_score,
            red_flags=report.red_flags,
            matched_departement=report.matched_departement,
            recommended_action=report.recommended_action,
            estimated_wait_minutes=report.estimated_wait_minutes,
            capacity_flag=report.capacity_flag,
        )
        session.add(db_report)
        if db is None:
            session.commit()
        else:
            session.flush()
        session.refresh(db_report)
        return report
    finally:
        if db is None:
            session.close()


def get_latest_structured_report(patient_id: str, db=None) -> Optional[Report]:
    session = db or _open_session()
    try:
        db_report = (
            session.query(ReportDB)
            .filter(ReportDB.patient_id == patient_id)
            .order_by(ReportDB.created_at.desc(), ReportDB.id.desc())
            .limit(1)
            .first()
        )
        if db_report is None:
            return None
        return Report(
            patient_id=db_report.patient_id,
            triage_level=db_report.triage_level,
            confidence_score=db_report.confidence_score,
            red_flags=db_report.red_flags,
            matched_departement=db_report.matched_departement,
            recommended_action=db_report.recommended_action,
            estimated_wait_minutes=db_report.estimated_wait_minutes,
            capacity_flag=db_report.capacity_flag,
        )
    finally:
        if db is None:
            session.close()


# Department slots. These always run inside the caller's transaction.

def list_departments(db) -> list[DepartmentDB]:
    return db.query(DepartmentDB).all()


def decrement_department_slot(department_id: str, db) -> bool:
    """Take one slot atomically. False if none was left."""
    updated = (
        db.query(DepartmentDB)
        .filter(DepartmentDB.department_id == department_id, DepartmentDB.available_slots > 0)
        .update({DepartmentDB.available_slots: DepartmentDB.available_slots - 1}, synchronize_session=False)
    )
    return updated == 1


def increment_department_slot(department_id: str, db) -> None:
    db.query(DepartmentDB).filter(DepartmentDB.department_id == department_id).update(
        {DepartmentDB.available_slots: DepartmentDB.available_slots + 1}, synchronize_session=False
    )
    db.expire_all()


def save_slot_reservation(patient_id: str, department_id: str, db) -> None:
    db.add(SlotReservationDB(patient_id=patient_id, department_id=department_id))
    db.flush()


def get_active_reservations(patient_id: str, db) -> list[SlotReservationDB]:
    return (
        db.query(SlotReservationDB)
        .filter(SlotReservationDB.patient_id == patient_id, SlotReservationDB.released_at.is_(None))
        .all()
    )


def close_slot_reservation(reservation_id: int, released_at, db) -> bool:
    """Mark a reservation released. False if it already was."""
    updated = (
        db.query(SlotReservationDB)
        .filter(SlotReservationDB.id == reservation_id, SlotReservationDB.released_at.is_(None))
        .update({SlotReservationDB.released_at: released_at}, synchronize_session=False)
    )
    return updated == 1
