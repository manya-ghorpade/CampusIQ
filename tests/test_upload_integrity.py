import json

import pandas as pd
import pytest

from database.db import connect
from services.upload_service import process_upload, validate_frame


def _upload(path, rows, mode="incremental"):
    return process_upload(pd.DataFrame(rows), db_path=path, mode=mode, trigger_analytics=False)


def _student(path, student_id="S1"):
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM students WHERE student_id=?", (student_id,)).fetchone()
        return dict(row) if row else None


@pytest.mark.parametrize("student_id", [None, "", "   "])
def test_rejects_missing_and_blank_student_ids_before_db_initialization(tmp_path, student_id):
    path = tmp_path / "invalid.db"
    result = _upload(path, [{"student_id": student_id, "status": "Placed"}])
    assert not result["ok"]
    assert "student ID" in " ".join(result["errors"])
    if path.exists():
        with connect(path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 0
            assert conn.execute("SELECT upload_status FROM upload_history").fetchone()[0] == "failed"


def test_rejects_duplicate_ids_after_normalization(tmp_path):
    errors, _ = validate_frame(pd.DataFrame([
        {"student_id": " A1 ", "status": "Placed"},
        {"student_id": "A1", "status": "Not Placed"},
    ]))
    assert any("Duplicate student IDs" in error for error in errors)


@pytest.mark.parametrize("status", [None, "", "  ", "maybe"])
def test_rejects_blank_or_unknown_status(tmp_path, status):
    path = tmp_path / "invalid.db"
    result = _upload(path, [{"student_id": "S1", "status": status}])
    assert not result["ok"]
    with connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 0
        assert conn.execute("SELECT upload_status FROM upload_history").fetchone()[0] == "failed"


@pytest.mark.parametrize(("raw", "expected"), [(" yes ", "Placed"), ("unplaced", "Not Placed"), (" NO ", "Not Placed")])
def test_normalizes_supported_status_aliases(tmp_path, raw, expected):
    path = tmp_path / "valid.db"
    assert _upload(path, [{"student_id": " S1 ", "status": raw}])["ok"]
    assert _student(path)["student_id"] == "S1"
    assert _student(path)["placement_status"] == expected


def test_normalizes_numeric_ids_to_same_key_across_uploads(tmp_path):
    path = tmp_path / "ids.db"
    assert _upload(path, [{"student_id": 1.0, "status": "Placed"}])["ok"]
    result = _upload(path, [{"student_id": " 1 ", "status": "Not Placed"}])
    assert result["ok"] and result["inserted"] == 0 and result["updated"] == 1
    assert _student(path, "1")["placement_status"] == "Not Placed"


def test_normalizes_ids_consistently_in_full_snapshot_mode(tmp_path):
    path = tmp_path / "snapshot-ids.db"
    assert _upload(path, [{"student_id": "S1", "status": "Placed"}])["ok"]
    result = _upload(path, [{"student_id": " S1 ", "status": "Not Placed"}], mode="full_snapshot")
    assert result["ok"] and result["inserted"] == 0 and result["updated"] == 1
    assert _student(path, "S1")["is_active"] == 1


@pytest.mark.parametrize("value", ["abc", float("inf")])
def test_rejects_invalid_numeric_columns(tmp_path, value):
    result = _upload(tmp_path / "numeric.db", [{"student_id": "S1", "status": "Placed", "degree_p": value}])
    assert not result["ok"]


def test_missing_optional_numeric_value_is_stored_as_null(tmp_path):
    path = tmp_path / "missing-numeric.db"
    assert _upload(path, [{"student_id": "S1", "status": "Placed", "degree_p": float("nan")}])["ok"]
    assert json.loads(_student(path)["payload"])["degree_p"] is None


@pytest.mark.parametrize("value", [-0.01, 100.01])
def test_rejects_percentages_outside_zero_to_100(tmp_path, value):
    result = _upload(tmp_path / "range.db", [{"student_id": "S1", "status": "Placed", "degree_p": value}])
    assert not result["ok"]
    assert "0 to 100" in " ".join(result["errors"])


def test_coerces_numeric_strings_and_salary_alias_to_numeric_fields(tmp_path):
    path = tmp_path / "numeric.db"
    result = _upload(path, [{"student_id": "S1", "status": "Placed", "degree_p": "75.5", "ctc": "1000000000000"}])
    student = _student(path)
    assert result["ok"]
    assert student["salary"] == 1_000_000_000_000.0
    assert json.loads(student["payload"])["salary"] == 1_000_000_000_000.0
    assert json.loads(student["payload"])["degree_p"] == 75.5


@pytest.mark.parametrize(("workex", "expected"), [(" Yes ", "Yes"), ("No", "No")])
def test_maps_workex_alias_into_normalized_field_and_payload(tmp_path, workex, expected):
    path = tmp_path / "workex.db"
    assert _upload(path, [{"student_id": "S1", "status": "Placed", "workex": workex}])["ok"]
    student = _student(path)
    assert student["work_experience"] == expected
    assert json.loads(student["payload"])["workex"] == expected


def test_incremental_partial_update_preserves_omitted_fields_and_history(tmp_path):
    path = tmp_path / "partial.db"
    assert _upload(path, [{
        "student_id": "S1", "status": "Placed", "name": "Asha", "degree_t": "Mkt&Fin",
        "workex": "Yes", "salary": "450000", "degree_p": "80", "extra": "kept",
    }])["ok"]
    result = _upload(path, [{"student_id": "S1", "status": "Not Placed", "degree_p": "81"}])
    student = _student(path)
    payload = json.loads(student["payload"])
    with connect(path) as conn:
        history = json.loads(conn.execute("SELECT changed_fields FROM student_history WHERE student_id='S1' ORDER BY history_id DESC").fetchone()[0])
    assert result["updated"] == 1
    assert (student["student_name"], student["specialisation"], student["work_experience"], student["salary"]) == ("Asha", "Mkt&Fin", "Yes", 450000.0)
    assert payload["extra"] == "kept" and payload["name"] == "Asha" and payload["degree_p"] == 81.0
    assert "salary" not in history and "work_experience" not in history and "extra" not in history


def test_explicit_blank_optional_values_clear_to_null_and_are_recorded(tmp_path):
    path = tmp_path / "clear.db"
    assert _upload(path, [{"student_id": "S1", "status": "Placed", "name": "Asha", "workex": "Yes", "salary": 450000}])["ok"]
    result = _upload(path, [{"student_id": "S1", "status": "Placed", "name": "  ", "workex": "", "salary": ""}])
    student = _student(path)
    payload = json.loads(student["payload"])
    with connect(path) as conn:
        history = json.loads(conn.execute("SELECT changed_fields FROM student_history WHERE student_id='S1' ORDER BY history_id DESC").fetchone()[0])
    assert result["updated"] == 1
    assert student["student_name"] is None and student["work_experience"] is None and student["salary"] is None
    assert payload["name"] is None and payload["workex"] is None and payload["salary"] is None
    assert history["student_name"] == {"from": "Asha", "to": None}


def test_new_record_with_omitted_optional_columns_stores_nulls(tmp_path):
    path = tmp_path / "minimal.db"
    assert _upload(path, [{"student_id": "S1", "status": "Placed"}])["ok"]
    student = _student(path)
    assert all(student[field] is None for field in ("student_name", "specialisation", "work_experience", "salary"))


def test_full_snapshot_archiving_rolls_back_if_student_write_fails(tmp_path):
    path = tmp_path / "rollback.db"
    assert _upload(path, [{"student_id": "S1", "status": "Placed"}])["ok"]
    with connect(path) as conn:
        conn.execute("CREATE TRIGGER reject_student_insert BEFORE INSERT ON students BEGIN SELECT RAISE(ABORT, 'forced failure'); END")
    result = _upload(path, [{"student_id": "S2", "status": "Placed"}], mode="full_snapshot")
    assert not result["ok"] and "rolled back" in result["errors"][0]
    assert _student(path, "S1")["is_active"] == 1
    assert _student(path, "S2") is None
    with connect(path) as conn:
        assert conn.execute("SELECT upload_status FROM upload_history ORDER BY upload_id DESC LIMIT 1").fetchone()[0] == "failed"

