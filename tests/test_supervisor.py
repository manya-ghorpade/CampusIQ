import pandas as pd

from agents.autonomous_analytics_agent import AutonomousAnalyticsAgent
from agents.data_processing_agent import DataProcessingAgent
from agents.prediction_agent import PredictionAgent
from agents.student_search_agent import StudentSearchAgent
from agents.supervisor import run_workflow
from database.db import connect


def sample_data():
    return pd.DataFrame(
        {
            "sl_no": [1, 2, 3, 4],
            "ssc_p": [65, 70, 80, 75],
            "degree_p": [60, 70, 82, 77],
            "workex": ["Yes", "No", "Yes", "No"],
            "etest_p": [60, 70, 85, 78],
            "specialisation": ["A", "B", "A", "B"],
            "mba_p": [62, 71, 84, 76],
            "status": ["Placed", "Not Placed", "Placed", "Not Placed"],
            "salary": [300000, None, 400000, None],
        }
    )


def test_supervisor_routes_upload_then_analytics_and_collects_results(monkeypatch):
    calls = []

    def ingest(self, dataframe, **kwargs):
        calls.append(("upload", dataframe, kwargs))
        return {"ok": True, "upload_id": 12, "inserted": 2, "updated": 0}

    def analytics(self, upload_id=None, **kwargs):
        calls.append(("analytics", upload_id, kwargs))
        return {"report_id": 45, "trigger": "automatic upload"}

    monkeypatch.setattr(DataProcessingAgent, "ingest", ingest)
    monkeypatch.setattr(AutonomousAnalyticsAgent, "run", analytics)
    frame = sample_data()
    state = run_workflow("upload", dataframe=frame, filename="new.csv", mode="incremental")

    assert [call[0] for call in calls] == ["upload", "analytics"]
    assert calls[0][1] is frame
    assert calls[0][2]["trigger_analytics"] is False
    assert calls[1][1] == 12 and calls[1][2]["automatic"] is True
    assert state["workflow_status"] == "completed"
    assert state["analytics_report_id"] == 45
    assert state["agent_output"]["upload"]["ok"] is True
    assert state["agent_output"]["analytics_report"]["report_id"] == 45
    assert state["upload_dataframe"] is None
    assert [item["node"] for item in state["execution_history"]] == [
        "supervisor_node",
        "data_processing_node",
        "autonomous_analytics_node",
        "response_node",
    ]


def test_supervisor_routes_analytics_task(monkeypatch):
    monkeypatch.setattr(AutonomousAnalyticsAgent, "run", lambda self, **kwargs: {"report_id": 6, **kwargs})
    state = run_workflow("analytics", upload_id=3)
    assert state["workflow_status"] == "completed"
    assert state["agent_output"]["analytics_report"]["upload_id"] == 3
    assert "autonomous_analytics_node" in [x["node"] for x in state["execution_history"]]


def test_supervisor_routes_search_task(monkeypatch):
    monkeypatch.setattr(StudentSearchAgent, "search", lambda self, **kwargs: [{"student_id": "7"}])
    state = run_workflow("search", query="find student 7")
    assert state["workflow_status"] == "completed"
    assert state["agent_output"]["search_results"] == [{"student_id": "7"}]


def test_supervisor_routes_prediction_train_and_predict(monkeypatch):
    monkeypatch.setattr(PredictionAgent, "train", lambda self, **kwargs: {"accuracy": 0.8})
    monkeypatch.setattr(PredictionAgent, "predict", lambda self, features, **kwargs: {"prediction": "Placed", "input": features})
    trained = run_workflow("prediction", action="train")
    predicted = run_workflow("prediction", action="predict", features={"degree_p": 80})
    assert trained["agent_output"]["prediction_result"] == {"accuracy": 0.8}
    assert predicted["agent_output"]["prediction_result"]["prediction"] == "Placed"


def test_supervisor_captures_agent_errors(monkeypatch):
    def fail(self, **kwargs):
        raise RuntimeError("search service unavailable")

    monkeypatch.setattr(StudentSearchAgent, "search", fail)
    state = run_workflow("search", query="placed students")
    assert state["workflow_status"] == "failed"
    assert "search service unavailable" in state["error_message"]
    assert state["execution_history"][-2] == {"node": "student_search_node", "status": "error"}


def test_failed_upload_does_not_trigger_analytics(monkeypatch):
    calls = []

    def reject(self, dataframe, **kwargs):
        return {"ok": False, "errors": ["invalid upload"]}

    def analytics(self, **kwargs):
        calls.append("analytics")
        return {"report_id": 99}

    monkeypatch.setattr(DataProcessingAgent, "ingest", reject)
    monkeypatch.setattr(AutonomousAnalyticsAgent, "run", analytics)
    state = run_workflow("upload", dataframe=sample_data(), filename="bad.csv")
    assert state["workflow_status"] == "failed"
    assert state["agent_output"]["upload"]["ok"] is False
    assert calls == []
    assert "autonomous_analytics_node" not in [x["node"] for x in state["execution_history"]]


def test_successful_upload_triggers_and_saves_analytics(tmp_path, monkeypatch):
    import services.analytics_service as analytics_service

    monkeypatch.setattr(analytics_service, "_llm_plan", lambda *args, **kwargs: ([], "Ollama unavailable in test"))
    db_path = tmp_path / "supervisor.db"
    state = run_workflow(
        "upload",
        dataframe=sample_data(),
        filename="sample.csv",
        mode="incremental",
        db_path=db_path,
    )

    assert state["workflow_status"] == "completed"
    assert state["agent_output"]["upload"]["ok"] is True
    assert state["agent_output"]["analytics_report"]["trigger"] == "automatic upload"
    assert state["analytics_report_id"] is not None
    with connect(db_path) as conn:
        assert conn.execute("SELECT count(*) FROM students").fetchone()[0] == 4
        assert conn.execute("SELECT count(*) FROM upload_history WHERE upload_status='success'").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM daily_analytics").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM analytics_reports").fetchone()[0] == 1


def test_analytics_failure_is_separate_from_committed_upload(tmp_path, monkeypatch):
    def fail(self, **kwargs):
        raise RuntimeError("report store unavailable")

    monkeypatch.setattr(AutonomousAnalyticsAgent, "run", fail)
    db_path = tmp_path / "analytics-failure.db"
    state = run_workflow("upload", dataframe=sample_data(), filename="sample.csv", db_path=db_path)
    assert state["workflow_status"] == "partial_failure"
    assert state["agent_output"]["upload"]["ok"] is True
    assert "report store unavailable" in state["analytics_error"]
    with connect(db_path) as conn:
        assert conn.execute("SELECT count(*) FROM students").fetchone()[0] == 4
        assert conn.execute("SELECT upload_status FROM upload_history").fetchone()[0] == "success"
        assert conn.execute("SELECT count(*) FROM daily_analytics").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM analytics_reports").fetchone()[0] == 0
        import json
        summary = json.loads(conn.execute("SELECT summary FROM upload_history").fetchone()[0])
        assert summary["analytics_status"] == "failed"
        assert summary["analytics_error"] == "report store unavailable"
