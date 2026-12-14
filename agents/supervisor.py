"""Central LangGraph workflow for the campus placement agents."""

from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    """Small, explicit state shared by the supervisor and agent nodes.

    ``upload_dataframe`` is transient input used only by the data node. The node
    clears it before returning; upload bytes and frames are never copied into
    execution history or persisted by the supervisor.
    """

    task_type: str
    user_request: str
    uploaded_file_metadata: dict[str, Any]
    upload_dataframe: Any
    import_mode: str
    student_filters: list[dict[str, Any]]
    agent_name: str
    agent_input: dict[str, Any]
    agent_output: dict[str, Any]
    workflow_status: str
    error_message: str
    analytics_error: str
    analytics_report_id: int
    execution_history: list[dict[str, str]]
    route_to: str


_TASK_NODES = {
    "upload": "data_processing_node",
    "data_processing": "data_processing_node",
    "analytics": "autonomous_analytics_node",
    "latest_report": "autonomous_analytics_node",
    "search": "student_search_node",
    "prediction": "prediction_node",
    "train": "prediction_node",
    "predict": "prediction_node",
}


def _event(state: WorkflowState, node: str, status: str) -> list[dict[str, str]]:
    return [*state.get("execution_history", []), {"node": node, "status": status}]


def supervisor_node(state: WorkflowState) -> dict[str, Any]:
    """Route explicit user operations deterministically; no LLM task guessing."""
    task = state.get("task_type", "").strip().lower()
    node = _TASK_NODES.get(task)
    if not node:
        return {
            "agent_name": "supervisor",
            "workflow_status": "failed",
            "error_message": f"Unsupported workflow task: {task or '(empty)'}",
            "route_to": "response_node",
            "execution_history": _event(state, "supervisor_node", "error"),
        }
    return {
        "agent_name": "supervisor",
        "workflow_status": "running",
        "route_to": node,
        "execution_history": _event(state, "supervisor_node", "routed"),
    }


def _after_supervisor(state: WorkflowState) -> str:
    return state.get("route_to", "response_node")


def data_processing_node(state: WorkflowState) -> dict[str, Any]:
    from agents.data_processing_agent import DataProcessingAgent

    try:
        result = DataProcessingAgent().ingest(
            state.get("upload_dataframe"),
            filename=state.get("uploaded_file_metadata", {}).get("filename", "upload.csv"),
            mode=state.get("import_mode", "incremental"),
            trigger_analytics=False,
            **state.get("agent_input", {}),
        )
        ok = bool(result.get("ok"))
        history = _event(state, "data_processing_node", "completed" if ok else "failed")
        return {
            "upload_dataframe": None,
            "agent_name": "data_processing_agent",
            "agent_output": {**state.get("agent_output", {}), "upload": result},
            "workflow_status": "running" if ok else "failed",
            "error_message": "" if ok else "; ".join(result.get("errors", [])),
            "execution_history": history,
        }
    except Exception as exc:
        return {
            "upload_dataframe": None,
            "agent_name": "data_processing_agent",
            "workflow_status": "failed",
            "error_message": f"Data processing failed: {exc}",
            "execution_history": _event(state, "data_processing_node", "error"),
        }


def _after_upload(state: WorkflowState) -> str:
    upload = state.get("agent_output", {}).get("upload", {})
    return "autonomous_analytics_node" if upload.get("ok") else "response_node"


def autonomous_analytics_node(state: WorkflowState) -> dict[str, Any]:
    from agents.autonomous_analytics_agent import AutonomousAnalyticsAgent
    from database.db import connect

    task = state.get("task_type")
    output = dict(state.get("agent_output", {}))
    try:
        agent = AutonomousAnalyticsAgent()
        if task == "latest_report":
            report = agent.latest(**state.get("agent_input", {}))
        else:
            values = dict(state.get("agent_input", {}))
            upload = output.get("upload", {})
            upload_id = upload.get("upload_id") if task in ("upload", "data_processing") else values.pop("upload_id", None)
            automatic = values.pop("automatic", task in ("upload", "data_processing"))
            report = agent.run(
                upload_id=upload_id,
                automatic=automatic,
                **values,
            )
        output["analytics_report"] = report
        analytics_status = report.get("status") if isinstance(report, dict) else None
        if task in ("upload", "data_processing"):
            upload_id=output.get("upload",{}).get("upload_id")
            if upload_id is not None:
                from services.upload_service import record_analytics_outcome
                analytics_error=("Analytics report execution failed after the import committed." if analytics_status in {"failed","error"} else None)
                record_analytics_outcome(upload_id,analytics_status or "completed",analytics_error,state.get("agent_input",{}).get("db_path"))
        report_id = report.get("report_id") if isinstance(report, dict) else None
        if report_id is None and report:
            upload_id = output.get("upload", {}).get("upload_id")
            with connect(state.get("agent_input", {}).get("db_path")) as conn:
                if upload_id is None:
                    row = conn.execute("SELECT report_id FROM analytics_reports ORDER BY report_id DESC LIMIT 1").fetchone()
                else:
                    row = conn.execute("SELECT report_id FROM analytics_reports WHERE upload_id=? ORDER BY report_id DESC LIMIT 1", (upload_id,)).fetchone()
            report_id = row["report_id"] if row else None
        history = _event(state, "autonomous_analytics_node", "completed")
        return {
            "agent_name": "autonomous_analytics_agent",
            "agent_output": output,
            "analytics_report_id": report_id,
            "workflow_status": "failed" if analytics_status == "failed" else "completed_with_warnings" if analytics_status == "completed_with_warnings" else "completed",
            "execution_history": history,
        }
    except Exception as exc:
        # The upload transaction has already committed. Keep its success result
        # and report the analytics failure separately so the UI cannot label
        # the upload itself as failed.
        output["analytics_status"] = "failed"
        output["analytics_error"] = str(exc)
        if task in ("upload", "data_processing"):
            upload_id=output.get("upload",{}).get("upload_id")
            if upload_id is not None:
                try:
                    from services.upload_service import record_analytics_outcome
                    record_analytics_outcome(upload_id,"failed",str(exc),state.get("agent_input",{}).get("db_path"))
                except Exception:
                    pass
        return {
            "agent_name": "autonomous_analytics_agent",
            "agent_output": output,
            "workflow_status": "partial_failure" if output.get("upload", {}).get("ok") else "failed",
            "analytics_error": str(exc),
            "error_message": "",
            "execution_history": _event(state, "autonomous_analytics_node", "error"),
        }


def student_search_node(state: WorkflowState) -> dict[str, Any]:
    from agents.student_search_agent import StudentSearchAgent

    try:
        values = dict(state.get("agent_input", {}))
        query = state.get("user_request", "")
        filters = state.get("student_filters")
        result = StudentSearchAgent().search(query=query, filters=filters, **values)
        if isinstance(result, dict) and isinstance(result.get("results"), list):
            search_results = result["results"]
            search_metadata = {key: value for key, value in result.items() if key != "results"}
        else:  # Keep compatibility with older/custom search agents returning a list.
            search_results = result
            search_metadata = {}
        return {
            "agent_name": "student_search_agent",
            "agent_output": {**state.get("agent_output", {}), "search_results": search_results, "search_metadata": search_metadata},
            "workflow_status": "completed",
            "execution_history": _event(state, "student_search_node", "completed"),
        }
    except Exception as exc:
        return {
            "agent_name": "student_search_agent",
            "workflow_status": "failed",
            "error_message": f"Student search failed: {exc}",
            "execution_history": _event(state, "student_search_node", "error"),
        }


def prediction_node(state: WorkflowState) -> dict[str, Any]:
    from agents.prediction_agent import PredictionAgent

    values = dict(state.get("agent_input", {}))
    action = values.pop("action", None)
    task = state.get("task_type")
    action = action or ("train" if task in ("train", "prediction") else "predict")
    try:
        agent = PredictionAgent()
        if action == "train":
            result = agent.train(**values)
        elif action == "predict":
            features = values.pop("features", None)
            if features is None:
                raise ValueError("Prediction requires a features mapping.")
            result = agent.predict(features, **values)
        else:
            raise ValueError(f"Unsupported prediction action: {action}")
        return {
            "agent_name": "prediction_agent",
            "agent_output": {**state.get("agent_output", {}), "prediction_result": result},
            "workflow_status": "completed",
            "execution_history": _event(state, "prediction_node", "completed"),
        }
    except Exception as exc:
        return {
            "agent_name": "prediction_agent",
            "workflow_status": "failed",
            "error_message": f"Prediction workflow failed: {exc}",
            "execution_history": _event(state, "prediction_node", "error"),
        }


def response_node(state: WorkflowState) -> dict[str, Any]:
    status = state.get("workflow_status", "completed")
    if status == "running":
        status = "completed"
    return {
        "workflow_status": status,
        "execution_history": _event(state, "response_node", "returned"),
    }


def _build_graph():
    from langgraph.graph import END, StateGraph

    graph = StateGraph(WorkflowState)
    graph.add_node("supervisor_node", supervisor_node)
    graph.add_node("data_processing_node", data_processing_node)
    graph.add_node("autonomous_analytics_node", autonomous_analytics_node)
    graph.add_node("student_search_node", student_search_node)
    graph.add_node("prediction_node", prediction_node)
    graph.add_node("response_node", response_node)
    graph.set_entry_point("supervisor_node")
    graph.add_conditional_edges(
        "supervisor_node",
        _after_supervisor,
        {
            "data_processing_node": "data_processing_node",
            "autonomous_analytics_node": "autonomous_analytics_node",
            "student_search_node": "student_search_node",
            "prediction_node": "prediction_node",
            "response_node": "response_node",
        },
    )
    graph.add_conditional_edges(
        "data_processing_node",
        _after_upload,
        {"autonomous_analytics_node": "autonomous_analytics_node", "response_node": "response_node"},
    )
    graph.add_edge("autonomous_analytics_node", "response_node")
    graph.add_edge("student_search_node", "response_node")
    graph.add_edge("prediction_node", "response_node")
    graph.add_edge("response_node", END)
    return graph.compile()


_GRAPH = None


def run_workflow(task: str | None = None, **kwargs: Any) -> WorkflowState:
    """Run an explicit task through the shared LangGraph supervisor workflow."""
    global _GRAPH
    task_type = task or kwargs.pop("task_type", "")
    upload_dataframe = kwargs.pop("dataframe", None)
    filename = kwargs.pop("filename", "upload.csv")
    file_size = kwargs.pop("file_size", None)
    import_mode = kwargs.pop("mode", kwargs.pop("import_mode", "incremental"))
    query = kwargs.pop("query", "")
    filters = kwargs.pop("filters", None)
    agent_input = dict(kwargs)
    initial: WorkflowState = {
        "task_type": task_type,
        "user_request": query,
        "uploaded_file_metadata": {"filename": filename, "size_bytes": file_size},
        "upload_dataframe": upload_dataframe,
        "import_mode": import_mode,
        "student_filters": filters,
        "agent_name": "supervisor",
        "agent_input": agent_input,
        "agent_output": {},
        "workflow_status": "pending",
        "error_message": "",
        "analytics_error": "",
        "execution_history": [],
    }
    try:
        if _GRAPH is None:
            _GRAPH = _build_graph()
        return _GRAPH.invoke(initial)
    except ImportError as exc:
        # Do not silently bypass orchestration if LangGraph is missing.
        return {
            **initial,
            "workflow_status": "failed",
            "error_message": f"LangGraph is required to run workflows: {exc}",
            "execution_history": [{"node": "supervisor_node", "status": "error"}],
        }
