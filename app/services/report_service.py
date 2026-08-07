from typing import Optional

from app.models.triage import Report
from app.storage import get_latest_structured_report


def get_latest_report(patient_id: str, db=None) -> Optional[Report]:
    return get_latest_structured_report(patient_id, db=db)
