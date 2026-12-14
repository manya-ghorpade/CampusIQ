import json

import pandas as pd
import pytest

from database.db import connect, initialize
from services.upload_service import process_upload


def _students(ids=("A", "B"), *, statuses=None):
    statuses = statuses or ["Placed"] * len(ids)
    return pd.DataFrame({
        "student_id": ids,
        "status": statuses,
        "degree_p": [70 + index for index in range(len(ids))],
        "salary": [300000 + index * 10000 for index in range(len(ids))],
    })


def _upload(db_path, data, **kwargs):
    return process_upload(data, db_path=db_path, trigger_analytics=False, **kwargs)


def _history(db_path, student_id):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT changed_fields FROM student_history WHERE student_id=? ORDER BY history_id",
            (student_id,),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def test_incremental_history_contains_only_actual_changed_fields(tmp_path):
    path = tmp_path / "changes.db"
    assert _upload(path, _students(("A",)))["ok"]
    changed = pd.DataFrame([{"student_id": "A", "status": "Not Placed", "degree_p": 71}])
    result = _upload(path, changed)
    entries = _history(path, "A")
    assert result["updated"] == 1
    assert entries[-1] == {
        "placement_status": {"from": "Placed", "to": "Not Placed"},
        "degree_p": {"from": 70.0, "to": 71.0},
    }


def test_incremental_omitted_fields_do_not_create_history_or_clear_values(tmp_path):
    path = tmp_path / "omitted.db"
    assert _upload(path, _students(("A",)))["ok"]
    before = len(_history(path, "A"))
    result = _upload(path, pd.DataFrame([{"student_id": "A", "status": "Placed"}]))
    with connect(path) as conn:
        student = conn.execute("SELECT salary,payload FROM students WHERE student_id='A'").fetchone()
    assert result["updated"] == 0
    assert len(_history(path, "A")) == before
    assert student["salary"] == 300000
    assert json.loads(student["payload"])["degree_p"] == 70.0


def test_full_snapshot_archival_is_recorded_once_and_only_for_active_absent_rows(tmp_path):
    path = tmp_path / "archive.db"
    assert _upload(path, _students(("A", "B")))["ok"]
    assert _upload(path, _students(("A",)), mode="full_snapshot")["ok"]
    assert _upload(path, _students(("A",)), mode="full_snapshot")["ok"]
    history = _history(path, "B")
    assert len(history) == 2  # creation plus one archival, despite another identical snapshot
    assert history[-1]["_lifecycle"] == {"from": "active", "to": "archived", "reason": "absent_from_full_snapshot"}
    with connect(path) as conn:
        assert conn.execute("SELECT is_active FROM students WHERE student_id='B'").fetchone()[0] == 0


def test_reappearing_student_is_reactivated_and_event_recorded(tmp_path):
    path = tmp_path / "reactivate.db"
    _upload(path, _students(("A", "B")))
    _upload(path, _students(("A",)), mode="full_snapshot")
    result = _upload(path, _students(("A", "B")))
    with connect(path) as conn:
        active = conn.execute("SELECT is_active FROM students WHERE student_id='B'").fetchone()[0]
    events = _history(path, "B")
    assert result["ok"] and active == 1
    assert events[-1]["_lifecycle"] == {"from": "archived", "to": "active", "reason": "reappeared_in_upload"}


def test_invalid_full_snapshot_is_saved_as_failed_without_archiving_or_snapshot(tmp_path):
    path = tmp_path / "invalid-snapshot.db"
    _upload(path, _students(("A", "B")))
    invalid = pd.DataFrame([{"student_id": "A", "status": ""}])
    result = process_upload(invalid, db_path=path, mode="full_snapshot", trigger_analytics=False)
    with connect(path) as conn:
        statuses = [row[0] for row in conn.execute("SELECT upload_status FROM upload_history ORDER BY upload_id")]
        snapshot_count = conn.execute("SELECT COUNT(*) FROM daily_analytics").fetchone()[0]
        archived = conn.execute("SELECT is_active FROM students WHERE student_id='B'").fetchone()[0]
        failed = conn.execute("SELECT summary,rejected_count FROM upload_history WHERE upload_id=?", (result["upload_id"],)).fetchone()
    summary = json.loads(failed["summary"])
    assert not result["ok"] and statuses == ["success", "failed"]
    assert snapshot_count == 1 and archived == 1 and failed["rejected_count"] == 1
    assert summary["errors"] and summary["failed_at"]


def test_failed_transaction_keeps_one_failure_record_and_no_snapshot(tmp_path):
    path = tmp_path / "failed-transaction.db"
    initialize(path)
    with connect(path) as conn:
        conn.execute("CREATE TRIGGER fail_insert BEFORE INSERT ON students BEGIN SELECT RAISE(ABORT,'synthetic failure'); END")
    result = _upload(path, _students(("A",)))
    with connect(path) as conn:
        rows = conn.execute("SELECT upload_status,summary FROM upload_history").fetchall()
        snapshots = conn.execute("SELECT COUNT(*) FROM daily_analytics").fetchone()[0]
        students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    assert not result["ok"] and result["upload_id"]
    assert len(rows) == 1 and rows[0]["upload_status"] == "failed"
    assert "synthetic failure" in json.loads(rows[0]["summary"])["errors"][0]
    assert snapshots == students == 0


def test_successful_import_has_one_snapshot_and_lifecycle_counts(tmp_path):
    path = tmp_path / "snapshot.db"
    assert _upload(path, _students(("A", "B")))["ok"]
    result = _upload(path, _students(("A",)), mode="full_snapshot")
    with connect(path) as conn:
        snapshots = conn.execute("SELECT upload_id,total_students FROM daily_analytics ORDER BY snapshot_id").fetchall()
        upload = conn.execute("SELECT upload_status,summary FROM upload_history WHERE upload_id=?", (result["upload_id"],)).fetchone()
    assert len(snapshots) == 2
    assert snapshots[-1]["upload_id"] == result["upload_id"] and snapshots[-1]["total_students"] == 1
    assert upload["upload_status"] == "success"
    assert json.loads(upload["summary"])["archived_count"] == 1


def test_analytics_failure_does_not_reclassify_successful_import(tmp_path, monkeypatch):
    path = tmp_path / "analytics-failure.db"
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic analytics failure")
    monkeypatch.setattr("services.analytics_service.run_analytics", fail)
    result = process_upload(_students(("A",)), db_path=path, trigger_analytics=True)
    with connect(path) as conn:
        upload_status = conn.execute("SELECT upload_status FROM upload_history WHERE upload_id=?", (result["upload_id"],)).fetchone()[0]
        snapshots = conn.execute("SELECT COUNT(*) FROM daily_analytics WHERE upload_id=?", (result["upload_id"],)).fetchone()[0]
        summary = json.loads(conn.execute("SELECT summary FROM upload_history WHERE upload_id=?", (result["upload_id"],)).fetchone()[0])
    assert result["ok"] and result["analytics_status"] == "failed"
    assert result["analytics_error"] == "synthetic analytics failure"
    assert upload_status == "success" and snapshots == 1
    assert summary["analytics_status"] == "failed" and summary["analytics_error"] == "synthetic analytics failure"


def test_historical_analytics_reads_one_distinct_successful_snapshot_per_upload(tmp_path, monkeypatch):
    path = tmp_path / "history-compat.db"
    first = _upload(path, _students(("A", "B")))
    second = _upload(path, _students(("A", "B"), statuses=("Placed", "Not Placed")))
    monkeypatch.setattr("services.analytics_service._llm_plan", lambda *args, **kwargs: ([], "test fallback"))
    from services.analytics_service import _successful_upload_snapshots, run_analytics
    snapshots = _successful_upload_snapshots(path)
    assert [item["upload_id"] for item in snapshots] == [first["upload_id"], second["upload_id"]]
    report = run_analytics(upload_id=second["upload_id"], db_path=path)
    assert report["calculated_facts"]["history"]["previous_snapshot_upload_id"] == first["upload_id"]

