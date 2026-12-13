"""Readable Streamlit table formatting for student search results."""

from __future__ import annotations

import pandas as pd


_HIDDEN_FIELDS = {"payload", "updated_at", "created_at", "is_active"}
_LABELS = {
    "student_id": "Student ID",
    "student_name": "Student Name",
    "name": "Student Name",
    "student name": "Student Name",
    "placement_status": "Placement Status",
    "status": "Placement Status",
    "work_experience": "Work Experience",
    "workex": "Work Experience",
    "specialisation": "Specialisation",
    "specialization": "Specialisation",
    "salary": "Salary",
    "gender": "Gender",
    "ssc_p": "SSC Percentage",
    "hsc_p": "HSC Percentage",
    "degree_p": "Degree Percentage",
    "etest_p": "Employability Score",
    "mba_p": "MBA Percentage",
    "ssc_b": "SSC Board",
    "hsc_b": "HSC Board",
    "hsc_s": "HSC Stream",
    "degree_t": "Degree Type",
}
_ORDER = [
    "Student ID", "Student Name", "Placement Status", "Work Experience",
    "Specialisation", "Gender", "SSC Percentage", "HSC Percentage",
    "Degree Percentage", "Employability Score", "MBA Percentage", "Salary",
]


def format_student_search_results(results: list[dict]) -> pd.DataFrame:
    """Return a readable table while omitting absent names and internal fields."""
    if not results:
        return pd.DataFrame()

    rows = []
    for result in results:
        row = dict(result)
        student_id = next((row.get(key) for key in ("student_id", "sl_no", "id") if row.get(key) not in (None, "")), None)
        name = next((row.get(key) for key in ("student_name", "name", "student name") if row.get(key) not in (None, "")), None)
        status = next((row.get(key) for key in ("status", "placement_status") if row.get(key) not in (None, "")), None)
        work = next((row.get(key) for key in ("workex", "work_experience", "work experience") if row.get(key) not in (None, "")), None)

        formatted = {"Student ID": student_id}
        if name is not None:
            formatted["Student Name"] = name
        if status is not None:
            formatted["Placement Status"] = status
        if work is not None:
            formatted["Work Experience"] = work

        consumed = {"student_id", "sl_no", "id", "student_name", "name", "student name", "status", "placement_status", "workex", "work_experience", "work experience"}
        for key, value in row.items():
            if key in consumed or key in _HIDDEN_FIELDS or value is None:
                continue
            label = _LABELS.get(key, key.replace("_", " ").strip().title())
            if label in formatted:
                continue
            formatted[label] = value
        rows.append(formatted)

    frame = pd.DataFrame(rows)
    ordered = [name for name in _ORDER if name in frame.columns]
    remainder = [name for name in frame.columns if name not in ordered]
    return frame[ordered + remainder]
