import json

import pandas as pd
import pytest
import requests

from agents.student_search_agent import StudentSearchAgent
from database.db import connect
from services.search_service import _schema, _validate_plan, search_students
from services.upload_service import process_upload
from utils.search_ui_state import run_student_search_attempt
from utils.student_search_display import format_student_search_results


def sample_students():
    return pd.DataFrame({
        "sl_no": range(1, 9),
        "degree_p": [61, 72, 78, 83, 67, 91, 74, 69],
        "etest_p": [55, 62, 71, 88, 69, 93, 77, 65],
        "workex": ["No", "Yes"] * 4,
        "specialisation": ["Mkt&Fin", "Mkt&HR", "Mkt&Fin", "Mkt&HR", "Mkt&Fin", "Mkt&HR", "Mkt&Fin", "Mkt&HR"],
        "status": ["Placed", "Not Placed", "Placed", "Not Placed", "Not Placed", "Placed", "Placed", "Not Placed"],
        "salary": [310000, None, 250000, None, None, 420000, 380000, None],
    })


@pytest.fixture
def search_db(tmp_path):
    path = tmp_path / "search.db"
    result = process_upload(sample_students(), "search.csv", db_path=path, trigger_analytics=False)
    assert result["ok"]
    return path


def use_rules(monkeypatch):
    monkeypatch.setattr("services.search_service._interpret_with_llm", lambda *args, **kwargs: None)


def test_schema_uses_actual_database_and_payload_fields(search_db):
    with connect(search_db) as conn:
        fields, numeric = _schema(conn)
    assert {"student_id", "placement_status", "specialisation", "work_experience", "salary"} <= fields
    assert {"degree_p", "etest_p", "workex", "status"} <= fields
    assert {"degree_p", "etest_p", "salary"} <= numeric


def test_llm_returns_structured_json_and_receives_schema_not_records(monkeypatch):
    raw = {"filters": [{"field": "degree_p", "op": "gt", "value": 75}], "logical_operator": "AND", "action": "list", "sort_by": "degree_p", "sort_order": "DESC", "limit": 10}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": json.dumps(raw)}

    calls = []
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: calls.append(kwargs) or Response())
    from services.search_service import _interpret_with_llm
    result = _interpret_with_llm("top students by degree marks", {"degree_p", "status"}, {"degree_p"})
    prompt = calls[0]["json"]["prompt"]
    assert result == raw
    assert "degree_p" in prompt and "Never write SQL" in prompt
    assert "student records" not in prompt.lower()
    assert calls[0]["timeout"] == (2, 20)


def test_structured_plan_accepts_symbolic_comparators_and_null_sort_order(search_db):
    with connect(search_db) as conn:
        fields, numeric = _schema(conn)
    plan = _validate_plan({"filters": [{"field": "degree_p", "operator": ">", "value": "75"}], "logical_operator": "AND", "action": "search", "sort_by": "null", "sort_order": None, "limit": 50}, fields, numeric)
    assert plan["filters"] == [{"field": "degree_p", "op": "gt", "value": 75.0}]
    assert plan["action"] == "list" and plan["sort_by"] is None and plan["sort_order"] == "ASC"


def test_llm_plan_is_validated_then_executed_against_sqlite(search_db, monkeypatch):
    plan = {"filters": [{"field": "degree_p", "op": "gt", "value": 75}], "logical_operator": "AND", "action": "list", "sort_by": "degree_p", "sort_order": "DESC", "limit": 10}
    monkeypatch.setattr("services.search_service._interpret_with_llm", lambda *args, **kwargs: plan)
    result = StudentSearchAgent().search("degree marks above 75", db_path=search_db)
    assert result["interpretation_source"] == "llm"
    assert result["total"] == 3
    assert [r["degree_p"] for r in result["results"]] == [91, 83, 78]


def test_top_10_employability_alias_maps_to_etest_p_descending(search_db, monkeypatch):
    # Simulate the exact alias which triggered the live failure. It must resolve
    # to a schema-backed field before sort SQL can be constructed.
    raw = {"filters": [{"field": "employability_scores", "op": "gt", "value": 0}], "logical_operator": "AND", "action": "list", "sort_by": "employability_score", "sort_order": "ASC", "limit": 500}
    monkeypatch.setattr("services.search_service._interpret_with_llm", lambda *args, **kwargs: raw)
    result = StudentSearchAgent().search("Show the top 10 students based on employability score", db_path=search_db)
    assert result["sort_by"] == "etest_p"
    assert result["sort_order"] == "DESC"
    assert result["limit"] == 10
    assert result["filters"] == []  # Drop a fabricated >0 constraint for pure ranking.
    assert result["total"] == 8
    scores = [row["etest_p"] for row in result["results"]]
    assert scores == sorted(scores, reverse=True)
    assert len(scores) == 8  # The fixture contains eight students; the query limit remains ten.


def test_llm_employability_and_degree_aliases_resolve_for_filters(search_db, monkeypatch):
    raw = {"filters": [{"field": "employability_score", "operator": ">", "value": 70}, {"field": "degree_percentage", "operator": ">", "value": 75}], "logical_operator": "AND", "action": "list", "sort_by": "degree marks", "sort_order": "DESC", "limit": 50}
    monkeypatch.setattr("services.search_service._interpret_with_llm", lambda *args, **kwargs: raw)
    result = StudentSearchAgent().search("degree percentage above 75 and employability score above 70", db_path=search_db)
    assert [f["field"] for f in result["filters"]] == ["etest_p", "degree_p"]
    assert result["sort_by"] == "degree_p"
    assert all(row["degree_p"] > 75 and row["etest_p"] > 70 for row in result["results"])


def test_unknown_llm_sort_and_filter_fields_are_rejected(search_db, monkeypatch):
    raw = {"filters": [], "logical_operator": "AND", "action": "list", "sort_by": "student_age", "sort_order": "DESC", "limit": 10}
    monkeypatch.setattr("services.search_service._interpret_with_llm", lambda *args, **kwargs: raw)
    with pytest.raises(ValueError, match="Sort field.*unavailable"):
        StudentSearchAgent().search("top 10 by age", db_path=search_db)

    raw["sort_by"] = None
    raw["filters"] = [{"field": "student_age", "op": "gt", "value": 20}]
    with pytest.raises(ValueError, match="Field.*unavailable"):
        StudentSearchAgent().search("students older than 20", db_path=search_db)


@pytest.mark.parametrize(("query", "field", "expected"), [
    ("Find all students who are not placed", "status", "Not Placed"),
    ("Show students with degree marks above 75%", "degree_p", 75),
    ("Find placed students with salary greater than 300000", "salary", 300000),
    ("Show students with work experience", "workex", "Yes"),
    ("Find students from Mkt&Fin specialisation", "specialisation", "Mkt&Fin"),
    ("Show students with employability scores above 70", "etest_p", 70),
])
def test_deterministic_fallback_interprets_dynamic_queries(search_db, monkeypatch, query, field, expected):
    use_rules(monkeypatch)
    result = search_students(query, db_path=search_db, include_metadata=True)
    assert result["interpretation_source"] == "deterministic_fallback"
    assert result["filters"]
    matched_filter = next(item for item in result["filters"] if item["field"] == field)
    assert expected in matched_filter["value"] if isinstance(matched_filter["value"], list) else matched_filter["value"] == expected
    for row in result["results"]:
        assert row[field] is not None


def test_combined_filters_and_or_and_between(search_db, monkeypatch):
    use_rules(monkeypatch)
    above = search_students("Show students with degree marks above 70 and employability scores above 60", db_path=search_db, include_metadata=True)
    assert {f["field"] for f in above["filters"]} == {"degree_p", "etest_p"}
    assert all(row["degree_p"] > 70 and row["etest_p"] > 60 for row in above["results"])

    plan = {"filters": [{"field": "salary", "op": "between", "value": [200000, 400000]}], "logical_operator": "AND", "action": "list", "sort_by": None, "sort_order": "ASC", "limit": 100}
    monkeypatch.setattr("services.search_service._interpret_with_llm", lambda *args, **kwargs: plan)
    salaries = StudentSearchAgent().search("salary between 200000 and 400000", db_path=search_db)
    assert salaries["total"] == 3
    assert all(200000 <= row["salary"] <= 400000 for row in salaries["results"])

    plan["filters"] = [{"field": "degree_p", "op": "gt", "value": 80}, {"field": "etest_p", "op": "gt", "value": 90}]
    plan["logical_operator"] = "OR"
    either = StudentSearchAgent().search("students with degree or employability scores above threshold", db_path=search_db)
    assert either["logical_operator"] == "OR"
    assert either["total"] == 2


def test_count_top_n_and_high_score_queries(search_db, monkeypatch):
    use_rules(monkeypatch)
    count = search_students("Count students who are placed", db_path=search_db, include_metadata=True)
    assert count["action"] == "count" and count["total"] == 4 and count["results"] == []

    top = search_students("Show the top 3 students based on employability score", db_path=search_db, include_metadata=True)
    assert top["sort_by"] == "etest_p" and top["limit"] == 3
    assert [row["etest_p"] for row in top["results"]] == [93, 88, 77]

    high = search_students("Find students who are not placed but have high employability scores", db_path=search_db, include_metadata=True)
    assert high["logical_operator"] == "AND"
    assert all(row["status"] == "Not Placed" and row["etest_p"] >= 70 for row in high["results"])


def test_explicit_or_query_and_sql_injection_are_safe(search_db, monkeypatch):
    plan = {"filters": [{"field": "status", "op": "eq", "value": "Placed"}, {"field": "workex", "op": "eq", "value": "No"}], "logical_operator": "OR", "action": "list", "sort_by": None, "sort_order": "ASC", "limit": 100}
    monkeypatch.setattr("services.search_service._interpret_with_llm", lambda *args, **kwargs: plan)
    result = StudentSearchAgent().search("placed or no experience", db_path=search_db)
    assert result["total"] == 5

    with pytest.raises(ValueError, match="unavailable"):
        search_students(filters=[{"field": "status); DROP TABLE students;--", "op": "eq", "value": "Placed"}], db_path=search_db)
    with connect(search_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 8


@pytest.mark.parametrize("filter_item", [
    {"field": "does_not_exist", "op": "eq", "value": "x"},
    {"field": "status", "op": "raw_sql", "value": "x"},
    {"field": "degree_p", "op": "gt", "value": "high"},
    {"field": "specialisation", "op": "gt", "value": 4},
    {"field": "salary", "op": "between", "value": [400000, 200000]},
])
def test_invalid_filters_are_rejected(search_db, filter_item):
    with pytest.raises(ValueError):
        search_students(filters=[filter_item], db_path=search_db)


def test_search_service_legacy_list_and_agent_metadata_shapes(search_db, monkeypatch):
    use_rules(monkeypatch)
    legacy = search_students("Find all students who are not placed", db_path=search_db)
    detailed = StudentSearchAgent().search("Find all students who are not placed", db_path=search_db)
    assert isinstance(legacy, list)
    assert detailed["total"] == len(legacy)
    assert detailed["action"] == "list"


def test_workex_is_mapped_to_work_experience_for_yes_and_no(search_db, monkeypatch):
    use_rules(monkeypatch)
    all_results = search_students(db_path=search_db)
    assert {row["work_experience"] for row in all_results} == {"Yes", "No"}

    yes_results = search_students("Show students with work experience", db_path=search_db)
    no_results = search_students(filters=[{"field": "workex", "op": "eq", "value": "No"}], db_path=search_db)
    assert yes_results and all(row["work_experience"] == "Yes" for row in yes_results)
    assert no_results and all(row["work_experience"] == "No" for row in no_results)


def test_missing_source_student_name_is_omitted_and_student_id_is_displayed(search_db):
    result = search_students(db_path=search_db)
    assert result and all("student_name" not in row for row in result)
    display = format_student_search_results(result)
    assert "Student ID" in display.columns
    assert "Student Name" not in display.columns
    assert display["Student ID"].tolist() == [row["student_id"] for row in result]


def test_existing_source_student_name_is_preserved(tmp_path):
    data = sample_students()
    data["student_name"] = [f"Student {i}" for i in range(1, len(data) + 1)]
    db_path = tmp_path / "named.db"
    assert process_upload(data, "named.csv", db_path=db_path, trigger_analytics=False)["ok"]
    result = search_students(db_path=db_path)
    assert all(row.get("student_name") for row in result)
    display = format_student_search_results(result)
    assert "Student Name" in display.columns
    assert display["Student Name"].iloc[0] == "Student 1"


def test_natural_and_structured_results_share_readable_formatting(search_db, monkeypatch):
    use_rules(monkeypatch)
    natural = StudentSearchAgent().search("Show students with work experience", db_path=search_db)
    natural_table = format_student_search_results(natural["results"])
    assert set(natural_table["Work Experience"]) == {"Yes"}
    assert "Student ID" in natural_table.columns
    assert "Degree Percentage" in natural_table.columns
    assert "Employability Score" in natural_table.columns
    assert "Placement Status" in natural_table.columns
    assert "Salary" in natural_table.columns
    assert "updated_at" not in natural_table.columns

    structured = StudentSearchAgent().search(filters=[{"field": "workex", "op": "eq", "value": "No"}], db_path=search_db)
    structured_table = format_student_search_results(structured["results"])
    assert set(structured_table["Work Experience"]) == {"No"}
    assert structured_table["Student ID"].tolist() == [row["student_id"] for row in structured["results"]]


def test_new_search_clears_previous_results_and_filters_before_failure():
    session_state = {"search_results": [{"student_id": "old"}], "search_metadata": {"total": 1, "filters": [{"field": "status"}]}}

    def failed_search(*args, **kwargs):
        return {"workflow_status": "failed", "error_message": "unsupported query"}

    response = run_student_search_attempt(session_state, failed_search, "search", query="new query")
    assert response["workflow_status"] == "failed"
    assert "search_results" not in session_state
    assert "search_metadata" not in session_state

    session_state.update({"search_results": [{"student_id": "stale"}], "search_metadata": {"total": 1}})
    def raised_search(*args, **kwargs):
        raise RuntimeError("database failure")
    with pytest.raises(RuntimeError):
        run_student_search_attempt(session_state, raised_search, "search", query="another query")
    assert "search_results" not in session_state and "search_metadata" not in session_state


def test_ollama_timeout_uses_deterministic_schema_aware_fallback(search_db, monkeypatch):
    def timeout(*args, **kwargs):
        raise requests.exceptions.ReadTimeout("Ollama search timed out")
    monkeypatch.setattr("services.search_service._interpret_with_llm", timeout)
    result = StudentSearchAgent().search("Find placed students with degree marks above 75", db_path=search_db)
    assert result["interpretation_source"] == "deterministic_fallback"
    assert result["total"] > 0
    assert all(row["status"] == "Placed" and row["degree_p"] > 75 for row in result["results"])


def test_supervisor_passes_search_results_and_metadata_to_streamlit(search_db, monkeypatch):
    from agents.supervisor import run_workflow
    plan = {"filters": [{"field": "status", "op": "eq", "value": "Placed"}], "logical_operator": "AND", "action": "count", "sort_by": None, "sort_order": "ASC", "limit": 100}
    monkeypatch.setattr("services.search_service._interpret_with_llm", lambda *args, **kwargs: plan)
    state = run_workflow("search", query="Count students who are placed", db_path=search_db)
    assert state["workflow_status"] == "completed"
    output = state["agent_output"]
    assert output["search_results"] == []
    assert output["search_metadata"]["action"] == "count"
    assert output["search_metadata"]["total"] == 4
