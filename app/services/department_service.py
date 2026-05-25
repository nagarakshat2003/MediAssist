from typing import Optional

from app.db import SessionLocal, DepartmentDB


def match_department_for_triage_level(triage_level: str) -> tuple[Optional[DepartmentDB], str]:
    """Find the first available department for the triage level and reserve one slot.

    Returns a tuple of (department, capacity_flag).
    """
    db = SessionLocal()
    try:
        departments = (
            db.query(DepartmentDB)
            .filter(DepartmentDB.available_slots > 0)
            .all()
        )

        # Match by accepted triage levels and prefer departments with more available slots.
        candidates = [
            dept for dept in departments
            if dept.accepts_triage_levels and triage_level in dept.accepts_triage_levels
        ]
        if not candidates:
            return None, "NO_CAPACITY"

        candidates.sort(key=lambda dept: (-dept.available_slots, dept.name))
        chosen = candidates[0]
        slots_before = chosen.available_slots
        if slots_before <= 0:
            return None, "NO_CAPACITY"

        if slots_before >= 3:
            capacity_flag = "HIGH"
        elif slots_before == 2:
            capacity_flag = "MEDIUM"
        else:
            capacity_flag = "LOW"

        chosen.available_slots = slots_before - 1
        db.commit()
        db.refresh(chosen)
        return chosen, capacity_flag
    finally:
        db.close()
