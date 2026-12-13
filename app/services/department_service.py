from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from app.db import DepartmentDB
from app.storage import (
    close_slot_reservation,
    decrement_department_slot,
    get_active_reservations,
    increment_department_slot,
    list_departments,
    save_slot_reservation,
)

PEDIATRIC_SPECIALTY = "Child Health"
ADULT_AGE = 18


def _capacity_flag(slots_before: int) -> str:
    if slots_before >= 3:
        return "HIGH"
    if slots_before == 2:
        return "MEDIUM"
    return "LOW"


def release_patient_slots(patient_id: str, db: Session) -> int:
    """Free every slot the patient holds. Returns the number released. Does not commit."""
    released = 0
    for reservation in get_active_reservations(patient_id, db):
        if close_slot_reservation(reservation.id, datetime.utcnow(), db):
            increment_department_slot(reservation.department_id, db)
            released += 1
    return released


def match_department_for_triage_level(
    triage_level: str, patient_id: str, is_child: bool, db: Session
) -> tuple[Optional[DepartmentDB], str]:
    """Reserve one slot in a suitable department. Does not commit.

    A patient holds at most one slot, so any earlier one is released first.
    Returns a tuple of (department, capacity_flag).
    """
    release_patient_slots(patient_id, db)

    candidates = [
        dept for dept in list_departments(db)
        if dept.available_slots > 0
        and triage_level in (dept.accepts_triage_levels or [])
        and (is_child or dept.specialty != PEDIATRIC_SPECIALTY)
    ]
    # Prefer departments with more available slots, then alphabetical order.
    candidates.sort(key=lambda dept: (-dept.available_slots, dept.name))

    for dept in candidates:
        # The decrement is atomic; it fails if another request took the last slot.
        if decrement_department_slot(dept.department_id, db):
            db.refresh(dept)
            save_slot_reservation(patient_id, dept.department_id, db)
            return dept, _capacity_flag(dept.available_slots + 1)

    return None, "NO_CAPACITY"
