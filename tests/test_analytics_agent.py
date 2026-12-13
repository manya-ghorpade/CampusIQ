import json

import pandas as pd
import pytest
import requests

from database.db import connect
from services.analytics_service import (
    _make_recommendations,
    _plan,
    _llm_plan,
    _validate_plan,
    _validate_review,
    _compact_review_result,
    build_tool_registry,
    execute_analysis_tool,
    latest_report,
    run_analytics,
)
from services.upload_service import process_upload


def analytics_data(n=12):
    return pd.DataFrame(
        {
            "sl_no": range(1, n + 1),
            "gender": ["F", "M"] * (n // 2),
            "ssc_p": [60 + i for i in range(n)],
            "degree_p": [55 + i * 2 for i in range(n)],
            "workex": ["Yes", "No"] * (n // 2),
            "specialisation": ["A", "B"] * (n // 2),
            "status": ["Placed", "Not Placed"] * (n // 2),
            "salary": [300000 + i * 10000 if i % 2 == 0 else None for i in range(n)],
        }
    )


def seeded_db(tmp_path, data=None):
    path = tmp_path / "analytics.db"
    result = process_upload(data if data is not None else analytics_data(), "synthetic.csv", db_path=path, trigger_analytics=False)
    assert result["ok"]
    return path


def plan_item(tool, question="Answer the supported question"):
    return {"tool": tool, "reason": "The schema includes the required fields.", "question": question, "priority": "high"}


def test_llm_planner_accepts_valid_data_aware_plan(monkeypatch):
    data = analytics_data()
    registry = build_tool_registry(data, [])
    raw = {"objective": "Compare scores and placement", "selected_analyses": [plan_item("academic_ssc_p")]}
    monkeypatch.setattr("services.analytics_service._llm_plan", lambda *args, **kwargs: raw)
    plan, source, note = _plan({"schema": list(data.columns)}, registry, set(), 8)
    assert plan["selected_analyses"][0]["tool"] == "academic_ssc_p"
    assert source == "llm"
    assert "Ollama selected" in note


def test_ollama_json_planner_request_is_structured_and_mockable(monkeypatch):
    raw = {"objective": "Compare placement outcomes", "selected_analyses": [plan_item("placement_summary")]}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": json.dumps(raw)}

    calls = []
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: calls.append((url, kwargs)) or FakeResponse())
    result = _llm_plan({"schema": ["status"]}, [{"name": "placement_summary"}], [], 1)
    assert result == raw
    assert calls[0][1]["json"]["format"] == "json"
    assert calls[0][1]["json"]["options"]["num_predict"] > 0
    assert calls[0][1]["timeout"] == (2, 45)
    assert "placement_summary" in calls[0][1]["json"]["prompt"]


def test_invalid_json_uses_schema_aware_fallback(monkeypatch):
    data = analytics_data()
    registry = build_tool_registry(data, [])

    def invalid(*args, **kwargs):
        raise json.JSONDecodeError("bad", "{", 0)

    monkeypatch.setattr("services.analytics_service._llm_plan", invalid)
    plan, source, note = _plan({}, registry, set(), 8)
    assert source == "deterministic_fallback"
    assert plan["selected_analyses"]
    assert "Schema-aware investigator selected" in note


def test_unknown_tool_names_are_rejected():
    registry = build_tool_registry(analytics_data(), [])
    with pytest.raises(ValueError, match="Unknown or unavailable"):
        _validate_plan({"objective": "test", "selected_analyses": [plan_item("run_python")]}, registry, set(), 8)


def test_missing_column_tool_is_rejected():
    data = analytics_data().drop(columns=["salary"])
    registry = build_tool_registry(data, [])
    assert "analyse_salary" not in registry
    with pytest.raises(ValueError, match="Unknown or unavailable"):
        _validate_plan({"objective": "test", "selected_analyses": [plan_item("analyse_salary")]}, registry, set(), 8)


def test_selected_tool_executes_and_reports_real_score_statistics():
    data = analytics_data()
    registry = build_tool_registry(data, [])
    result = execute_analysis_tool("academic_ssc_p", data, {}, [], registry)
    values = result["calculated_values"]["by_placement_outcome"]
    assert result["execution_status"] == "completed"
    assert result["sample_size"] == len(data)
    assert values["Placed"]["mean"] == pytest.approx(data.loc[data.status == "Placed", "ssc_p"].mean())
    assert values["Not Placed"]["mean"] == pytest.approx(data.loc[data.status == "Not Placed", "ssc_p"].mean())


def test_review_validation_preserves_unanswered_questions_and_allowed_followup():
    registry = build_tool_registry(analytics_data(), [])
    result = _validate_review(
        {"review_status": "needs_more_investigation", "answered_questions": ["placement rate"], "important_findings": ["placement_summary: six placed records"], "unanswered_questions": ["salary distribution"], "additional_tool_names": ["analyse_salary"], "reason": "Salary is available but not yet examined."},
        registry,
        {"placement_summary"},
        3,
    )
    assert result["unanswered_questions"] == ["salary distribution"]
    assert result["additional_tool_names"] == ["analyse_salary"]


def test_followup_review_runs_new_tool_and_stops_when_sufficient(tmp_path, monkeypatch):
    db_path = seeded_db(tmp_path)
    monkeypatch.setattr("services.analytics_service._llm_plan", lambda *args, **kwargs: {"objective": "Review outcomes", "selected_analyses": [plan_item("placement_summary")]})
    reviews = iter([
        {"review_status": "needs_more_investigation", "answered_questions": ["placement rate"], "important_findings": [], "unanswered_questions": ["salary distribution"], "additional_tool_names": ["analyse_salary"], "reason": "The salary field has not been examined."},
        {"review_status": "sufficient_evidence", "answered_questions": ["placement rate", "salary distribution"], "important_findings": [], "unanswered_questions": [], "additional_tool_names": [], "reason": "The requested aggregate questions are answered."},
    ])
    monkeypatch.setattr("services.analytics_service._llm_review", lambda *args, **kwargs: next(reviews))
    report = run_analytics(db_path=db_path)
    assert [x["tool"] for x in report["executed_analyses"]] == ["placement_summary", "analyse_salary"]
    assert report["follow_up_investigations"][0]["round"] == 1
    assert report["review_history"][-1]["review_status"] == "sufficient_evidence"
    assert report["llm"]["review_used"] is True
    assert report["execution_mode"] == "llm_planning_llm_review"


def test_repeated_tool_selection_is_rejected_and_not_reexecuted(tmp_path, monkeypatch):
    db_path = seeded_db(tmp_path)
    monkeypatch.setattr("services.analytics_service._llm_plan", lambda *args, **kwargs: {"objective": "Review outcomes", "selected_analyses": [plan_item("placement_summary")]})
    monkeypatch.setattr("services.analytics_service._llm_review", lambda *args, **kwargs: {"review_status": "needs_more_investigation", "answered_questions": [], "important_findings": [], "unanswered_questions": ["more"], "additional_tool_names": ["placement_summary"], "reason": "Repeat it."})
    report = run_analytics(db_path=db_path)
    names = [x["tool"] for x in report["executed_analyses"]]
    assert len(names) == len(set(names))
    assert report["review_history"][0]["selected_by"] == "deterministic_fallback"
    assert any("repeated follow-up" in reason.lower() for reason in report["llm"]["fallback_reasons"])


def test_followup_round_limit_is_respected(tmp_path, monkeypatch):
    db_path = seeded_db(tmp_path)
    monkeypatch.setattr("services.analytics_service._llm_plan", lambda *args, **kwargs: {"objective": "Explore outcomes", "selected_analyses": [plan_item("placement_summary")]})

    def request_more(context, tools, completed, limit):
        name = next(x["name"] for x in tools if x["name"] not in completed)
        return {"review_status": "needs_more_investigation", "answered_questions": [], "important_findings": [], "unanswered_questions": ["additional detail"], "additional_tool_names": [name], "reason": "A supported question remains."}

    monkeypatch.setattr("services.analytics_service._llm_review", request_more)
    report = run_analytics(db_path=db_path)
    assert len(report["follow_up_investigations"]) <= 3
    assert len(report["review_history"]) == 3


def test_ollama_unavailable_uses_recorded_deterministic_mode(tmp_path, monkeypatch):
    db_path = seeded_db(tmp_path)

    def unavailable(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr("services.analytics_service._llm_plan", unavailable)
    report = run_analytics(db_path=db_path)
    assert report["execution_mode"] == "deterministic_planning_review"
    assert report["llm"]["planning_used"] is False
    assert "ConnectionError" in report["llm"]["fallback_reasons"][0]
    assert report["executed_analyses"]


def test_recommendation_uses_calculated_group_evidence():
    result = {
        "tool": "analyse_specialisation",
        "execution_status": "completed",
        "calculated_values": {"field": "specialisation", "groups": [
            {"group": "A", "sample_size": 10, "placed": 9, "placement_rate_percent": 90.0},
            {"group": "B", "sample_size": 10, "placed": 2, "placement_rate_percent": 20.0},
        ]},
    }
    recommendations = _make_recommendations([result], [])
    assert recommendations
    assert "specialisation" in recommendations[0]["recommendation"]
    assert "90.00%" in recommendations[0]["evidence"]
    assert "20.00%" in recommendations[0]["evidence"]


def test_report_persistence_and_legacy_report_readability(tmp_path, monkeypatch):
    db_path = seeded_db(tmp_path)
    monkeypatch.setattr("services.analytics_service._llm_plan", lambda *args, **kwargs: {"objective": "Summarise placement", "selected_analyses": [plan_item("placement_summary")]})
    monkeypatch.setattr("services.analytics_service._llm_review", lambda *args, **kwargs: {"review_status": "sufficient_evidence", "answered_questions": ["placement rate"], "important_findings": [], "unanswered_questions": [], "additional_tool_names": [], "reason": "The main question is answered."})
    report = run_analytics(db_path=db_path)
    saved = latest_report(db_path)
    assert saved["schema_version"] == 2
    assert saved["execution_mode"] == "llm_planning_llm_review"
    assert saved["executed_analyses"][0]["calculated_values"]["valid_outcomes"] == len(analytics_data())
    with connect(db_path) as conn:
        conn.execute("INSERT INTO analytics_reports(upload_id,generated_at,report_content,status) VALUES(NULL,'old','{\"findings\":[\"legacy\"]}','completed')")
    legacy = latest_report(db_path)
    assert legacy["findings"] == ["legacy"]
    assert legacy["report_id"] > saved["report_id"]


def test_analysis_plan_tool_budget_is_enforced():
    registry = build_tool_registry(analytics_data(), [])
    selected = [plan_item(name) for name in list(registry)[:3]]
    raw = {"objective": "test", "selected_analyses": selected}
    with pytest.raises(ValueError, match="configured limit"):
        _validate_plan(raw, registry, set(), 2)


def test_llm_initial_plan_is_limited_to_three_and_total_tools_to_eight(tmp_path, monkeypatch):
    db_path = seeded_db(tmp_path)
    observed = {}
    def planner(context, tools, completed, limit):
        observed["limit"] = limit
        return {"objective": "Review cohort", "selected_analyses": [plan_item(tool["name"]) for tool in tools[:limit]]}
    monkeypatch.setattr("services.analytics_service._llm_plan", planner)
    monkeypatch.setattr("services.analytics_service._llm_review", lambda *args, **kwargs: {"review_status":"needs_more_investigation", "answered_questions":[], "important_findings":[], "unanswered_questions":["continue"], "additional_tool_names":[x["name"] for x in args[1][:args[3]]], "reason":"Use remaining available analyses."})
    report = run_analytics(db_path=db_path)
    assert observed["limit"] <= 3
    assert len(report["analysis_plan"]) <= 8
    assert len(report["executed_analyses"]) <= 8


def test_planning_timeout_falls_back_and_is_distinguished(tmp_path, monkeypatch):
    db_path = seeded_db(tmp_path)
    def timeout(*args, **kwargs): raise requests.exceptions.ReadTimeout("planner timed out")
    monkeypatch.setattr("services.analytics_service._llm_plan", timeout)
    report = run_analytics(db_path=db_path)
    assert report["llm"]["planning_used"] is False
    assert report["execution_mode"] == "llm_timeout_fallback"
    assert report["executed_analyses"]


def test_review_timeout_falls_back_and_records_reviewer_source(tmp_path, monkeypatch):
    db_path = seeded_db(tmp_path)
    monkeypatch.setattr("services.analytics_service._llm_plan", lambda *a, **k: {"objective":"Review", "selected_analyses":[plan_item("placement_summary")]})
    monkeypatch.setattr("services.analytics_service._llm_review", lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.ReadTimeout("review timed out")))
    report = run_analytics(db_path=db_path)
    assert report["llm"]["planning_used"] is True
    assert report["llm"]["review_used"] is False
    assert report["llm"]["review_mode"] == "deterministic_fallback"
    assert report["execution_mode"] == "llm_planning_deterministic_review"
    assert report["review_history"][0]["selected_by"] == "deterministic_fallback"


def test_planner_and_reviewer_use_separate_timeout_settings(monkeypatch):
    import services.analytics_service as analytics
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"response": json.dumps({"objective":"x", "selected_analyses": []})}
    calls=[]
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: calls.append(kwargs["timeout"]) or Response())
    analytics._llm_plan({}, [], [], 3)
    analytics._llm_review({}, [], [], 1)
    assert calls == [(2, analytics.OLLAMA_PLANNING_TIMEOUT_SECONDS), (2, analytics.OLLAMA_REVIEW_TIMEOUT_SECONDS)]
    assert calls[0] != calls[1]


def test_historical_comparison_uses_distinct_successful_uploads(tmp_path, monkeypatch):
    db_path = tmp_path / "history.db"
    monkeypatch.setattr("services.analytics_service._llm_plan", lambda context, tools, *args: {"objective":"Compare history", "selected_analyses":[plan_item("compare_history")]})
    first = process_upload(analytics_data(), "first.csv", db_path=db_path, trigger_analytics=False)
    assert first["ok"]
    changed = analytics_data()
    changed.loc[:3, "status"] = "Placed"
    second = process_upload(changed, "second.csv", db_path=db_path, trigger_analytics=False)
    assert second["ok"]
    report = run_analytics(upload_id=second["upload_id"], db_path=db_path)
    values = next(x["calculated_values"] for x in report["executed_analyses"] if x["tool"] == "compare_history")
    assert values["current_upload_id"] == second["upload_id"]
    assert values["previous_upload_id"] == first["upload_id"]
    assert report["calculated_facts"]["history"]["current_snapshot_upload_id"] == second["upload_id"]
    assert report["calculated_facts"]["history"]["previous_snapshot_upload_id"] == first["upload_id"]
    assert values["placement_rate_change_pp"] is not None


def test_missing_value_and_duplicate_identifier_reporting():
    data = analytics_data()
    data.loc[0, "sl_no"] = data.loc[1, "sl_no"]
    registry = build_tool_registry(data, [])
    quality = execute_analysis_tool("detect_anomalies", data, __import__("services.analytics_service", fromlist=["_base_facts"])._base_facts(data, []), [], registry)["calculated_values"]
    assert quality["missing_values_by_column"] == {"salary": len(data) // 2}
    assert quality["duplicate_identifier_rows"] == 2


def test_subgroup_counts_include_every_valid_category_and_missing_group():
    data = analytics_data(6)
    data["specialisation"] = ["A", "B", None, "C", "A", "B"]
    result = execute_analysis_tool("analyse_specialisation", data, {}, [], build_tool_registry(data, []))
    groups = result["calculated_values"]["groups"]
    assert {item["group"] for item in groups} == {"A", "B", "C", "Missing"}
    assert sum(item["sample_size"] for item in groups) == result["sample_size"]


def test_streamlit_status_display_and_legacy_compatibility():
    from utils.analytics_display import analytics_status_label
    assert analytics_status_label({"status":"completed", "execution_mode":"llm_planning_llm_review"}) == "Completed with LLM planning and LLM review"
    assert analytics_status_label({"status":"completed", "execution_mode":"llm_timeout_fallback"}).endswith("after an Ollama timeout")
    assert analytics_status_label({"status":"failed"}) == "Failed analytics execution"
    assert "legacy report" in analytics_status_label({"status":"completed", "execution_mode":"llm_assisted"}).lower()
    assert "not recorded" in analytics_status_label({"findings":[]}).lower()


def test_reviewer_context_is_compact_and_excludes_student_rows():
    compact = _compact_review_result({"tool":"analyse_specialisation", "question":"compare", "sample_size":20, "execution_status":"completed", "calculated_values":{"field":"specialisation", "groups":[{"group":"A","sample_size":10,"placed":8,"not_placed":2,"placement_rate_percent":80}, {"group":"B","sample_size":10,"placed":2,"not_placed":8,"placement_rate_percent":20}]}, "student_records":[{"name":"private"}]})
    assert compact["calculated_values"]["group_count"] == 2
    assert "student_records" not in compact
