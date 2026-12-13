from typing import Optional

from app.db import SessionLocal, TriageReportDB, ReportDB, init_db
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
            .order_by(ReportDB.created_at.desc())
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


def get_latest_triage_report(patient_id: str, db=None) -> Optional[TriageReport]:
    session = db or _open_session()
    try:
        db_report = (
            session.query(TriageReportDB)
            .filter(TriageReportDB.patient_id == patient_id)
            .order_by(TriageReportDB.created_at.desc())
            .limit(1)
            .first()
        )
        if db_report is None:
            return None
        return TriageReport(
            report_id=db_report.report_id,
            patient_id=db_report.patient_id,
            triage_level=db_report.triage_level,
            confidence_score=db_report.confidence_score,
            reasoning=db_report.reasoning,
            flag=db_report.flag,
            department_id=db_report.department_id,
            department_name=db_report.department_name,
            created_at=db_report.created_at,
        )
    finally:
        if db is None:
            session.close()
