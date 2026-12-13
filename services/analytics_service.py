"""Schema-aware analytics planning, safe tool execution, review, and reporting."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from config.settings import (
    MAX_ANALYTICS_INVESTIGATIONS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_PLANNING_TIMEOUT_SECONDS,
    OLLAMA_REVIEW_TIMEOUT_SECONDS,
)
from database.db import connect, frame


MAX_ANALYTICS_TOOLS = 8
MAX_INITIAL_PLAN_SELECTIONS = 3
_STATUS_NAMES = ("status", "placement_status")
_ID_NAMES = ("student_id", "id", "sl_no", "serial_no", "serial_number")
_SCORE_NAMES = ("ssc_p", "hsc_p", "degree_p", "mba_p", "etest_p")
_STATUS_MAP = {
    "placed": "Placed", "yes": "Placed", "true": "Placed",
    "not placed": "Not Placed", "unplaced": "Not Placed", "no": "Not Placed", "false": "Not Placed",
}


def _column(data: pd.DataFrame, names: tuple[str, ...] | list[str]) -> str | None:
    lookup = {str(c).strip().lower(): c for c in data.columns}
    return next((lookup[name] for name in names if name in lookup), None)


def _normal_status(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.lower().map(_STATUS_MAP)


def _numeric_series(data: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(data[column], errors="coerce")


def _numeric_columns(data: pd.DataFrame) -> list[str]:
    result = []
    id_col = _column(data, _ID_NAMES)
    for col in data.columns:
        if col == id_col:
            continue
        vals = _numeric_series(data, col)
        nonempty = data[col].notna().sum()
        if pd.api.types.is_numeric_dtype(data[col]) or (nonempty and vals.notna().sum() / nonempty >= 0.8):
            result.append(str(col))
    return result


def _base_facts(data: pd.DataFrame, history: list[dict[str, Any]]) -> dict[str, Any]:
    status_col = _column(data, _STATUS_NAMES)
    normalized = _normal_status(data[status_col]) if status_col else pd.Series(dtype="string")
    known = normalized.notna() if status_col else pd.Series(False, index=data.index)
    placed_count = int(normalized.eq("Placed").sum()) if status_col else 0
    unplaced_count = int(normalized.eq("Not Placed").sum()) if status_col else 0
    invalid_status = int((~known).sum()) if status_col else 0
    id_col = _column(data, _ID_NAMES)
    duplicate_ids = int(data[id_col].astype("string").duplicated(keep=False).sum()) if id_col else 0
    missing = {str(c): int(n) for c, n in data.isna().sum().items() if n}
    numeric = _numeric_columns(data)
    categorical = [str(c) for c in data.columns if str(c) not in numeric]
    placement = None
    if status_col:
        denominator = placed_count + unplaced_count
        placement = {
            "placed": placed_count,
            "not_placed": unplaced_count,
            "valid_outcomes": denominator,
            "invalid_outcomes": invalid_status,
            "rate_percent": round(100 * placed_count / denominator, 2) if denominator else None,
        }
    return {
        "schema": [str(c) for c in data.columns],
        "row_count": int(len(data)),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "placement": placement,
        "data_quality": {
            "missing_values_by_column": missing,
            "duplicate_identifier_rows": duplicate_ids,
            "invalid_placement_labels": invalid_status,
            "identifier_column_available": bool(id_col),
        },
        "history": {
            "snapshot_count": len(history),
            "previous_snapshot_available": bool(history),
        },
    }


def _spec(name: str, description: str, required: list[str], question: str, expected: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "required_columns": required,
        "question": question,
        "expected_output": expected,
        "validation_rules": ["Use only active stored rows", "Return measured values and sample sizes", "Do not infer causation"],
        "function": _execute_values,
    }


def build_tool_registry(data: pd.DataFrame, history: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build only tools supported by the actual columns and available history."""
    status = _column(data, _STATUS_NAMES)
    spec_col = _column(data, ("specialisation", "specialization"))
    work_col = _column(data, ("workex", "work_ex", "work_experience", "work experience"))
    gender_col = _column(data, ("gender",))
    degree_col = _column(data, ("degree_t", "degree_type"))
    salary_col = _column(data, ("salary",))
    registry: dict[str, dict[str, Any]] = {}

    if status:
        registry["placement_summary"] = _spec("placement_summary", "Calculate placed and not-placed counts and placement rate.", [str(status)], "What is the placement outcome distribution?", "Counts, denominator, and rate")
        for candidate in _SCORE_NAMES:
            score = _column(data, (candidate,))
            if score:
                name = f"academic_{candidate}"
                registry[name] = _spec(name, f"Compare {score} scores by placement outcome.", [str(score), str(status)], f"How do {score} scores differ by placement outcome?", "Per-outcome sample size and descriptive score statistics")
        for name, col, label in (
            ("analyse_specialisation", spec_col, "specialisation"),
            ("analyse_work_experience", work_col, "work experience"),
            ("analyse_gender", gender_col, "gender"),
            ("analyse_degree_type", degree_col, "degree type"),
        ):
            if col and data[col].nunique(dropna=False) > 1:
                registry[name] = _spec(name, f"Compare placement outcomes across {label} groups.", [str(col), str(status)], f"How do placement rates vary across {label} groups?", "Group sizes, placed counts, and placement rates")
    if salary_col:
        required = [str(salary_col)] + ([str(status)] if status else [])
        registry["analyse_salary"] = _spec("analyse_salary", "Calculate salary distribution and, when possible, compare by placement outcome.", required, "What does recorded salary distribution look like?", "Valid sample size, mean, median, quartiles, and outcome groups when available")
    if history and status:
        registry["compare_history"] = _spec("compare_history", "Compare current aggregate outcomes with the preceding upload snapshot.", [str(status)], "How did placement and salary aggregates change since the previous snapshot?", "Current and previous cohorts, counts, rates, and salary change when available")
    if len(data.columns):
        required = [str(c) for c in (status, _column(data, _ID_NAMES)) if c]
        registry["detect_anomalies"] = _spec("detect_anomalies", "Count missing values, duplicate identifiers, and invalid placement labels.", required, "Are there data-quality issues that could affect interpretation?", "Missingness, duplicate identifier rows, invalid labels, and sample sizes")
    numeric = _numeric_columns(data)
    if numeric:
        registry["detect_outliers"] = _spec("detect_outliers", "Detect numerical outliers using the 1.5×IQR rule, separately for each available numeric field.", numeric, "Which numeric fields contain values outside the 1.5×IQR bounds?", "Per-field bounds, sample size, and outlier count")
    return registry


def analytics_tools(data: pd.DataFrame, history: list[dict[str, Any]]) -> dict[str, Any]:
    """Compatibility helper exposing schema-aware preliminary facts."""
    facts = _base_facts(data, history)
    facts["available_analyses"] = list(build_tool_registry(data, history))
    return facts


def _group_placement(data: pd.DataFrame, group_col: str, status_col: str) -> dict[str, Any]:
    work = data[[group_col, status_col]].copy()
    work["_status"] = _normal_status(work[status_col])
    work = work[work["_status"].notna()]
    groups = []
    for key, group in work.groupby(group_col, dropna=False, sort=True):
        n = int(len(group))
        placed = int(group["_status"].eq("Placed").sum())
        groups.append({"group": "Missing" if pd.isna(key) else str(key), "sample_size": n, "placed": placed, "not_placed": n - placed, "placement_rate_percent": round(100 * placed / n, 2) if n else None})
    return {"groups": groups, "sample_size": int(len(work)), "group_sizes": {x["group"]: x["sample_size"] for x in groups}, "limitations": ["Group differences are descriptive associations and do not establish causation."]}


def _execute_values(name: str, data: pd.DataFrame, facts: dict[str, Any], history: list[dict[str, Any]], spec: dict[str, Any]) -> tuple[Any, int, dict[str, int], list[str]]:
    required = spec["required_columns"]
    status_col = _column(data, _STATUS_NAMES)
    limitations: list[str] = []
    group_sizes: dict[str, int] = {}
    sample_size = len(data)
    if name == "placement_summary":
        values = facts.get("placement") or {"placed": 0, "not_placed": 0, "valid_outcomes": 0, "invalid_outcomes": 0, "rate_percent": None}
        sample_size = values["valid_outcomes"]
        if values["invalid_outcomes"]:
            limitations.append(f"{values['invalid_outcomes']} rows have placement labels outside the recognized placed/not-placed values.")
        return values, sample_size, {"Placed": values["placed"], "Not Placed": values["not_placed"]}, limitations
    if name.startswith("academic_"):
        score_col = next((c for c in data.columns if str(c).lower() == name.removeprefix("academic_")), None)
        values = _numeric_series(data, score_col)
        labels = _normal_status(data[status_col])
        work = pd.DataFrame({"score": values, "outcome": labels}).dropna()
        by_outcome = {}
        for outcome, group in work.groupby("outcome", sort=True):
            stats = group["score"].agg(["count", "mean", "median", "std", "min", "max"])
            by_outcome[str(outcome)] = {"sample_size": int(stats["count"]), "mean": round(float(stats["mean"]), 3), "median": round(float(stats["median"]), 3), "std": round(float(stats["std"]), 3) if pd.notna(stats["std"]) else None, "min": round(float(stats["min"]), 3), "max": round(float(stats["max"]), 3)}
        group_sizes = {k: v["sample_size"] for k, v in by_outcome.items()}
        sample_size = int(len(work))
        if sample_size < len(data): limitations.append(f"{len(data) - sample_size} rows lacked a usable score or placement outcome.")
        return {"field": str(score_col), "by_placement_outcome": by_outcome}, sample_size, group_sizes, limitations
    if name in ("analyse_specialisation", "analyse_work_experience", "analyse_gender", "analyse_degree_type"):
        group_col = required[0]
        result = _group_placement(data, group_col, status_col)
        return {"field": str(group_col), **result}, result["sample_size"], result["group_sizes"], result["limitations"]
    if name == "analyse_salary":
        salary_col = _column(data, ("salary",))
        raw = _numeric_series(data, salary_col)
        vals = raw.dropna()
        stats = vals.quantile([.25, .5, .75]) if len(vals) else pd.Series(dtype=float)
        values: dict[str, Any] = {"field": str(salary_col), "count": int(len(vals)), "mean": round(float(vals.mean()), 2) if len(vals) else None, "median": round(float(vals.median()), 2) if len(vals) else None, "q1": round(float(stats.loc[.25]), 2) if len(vals) else None, "q3": round(float(stats.loc[.75]), 2) if len(vals) else None, "min": round(float(vals.min()), 2) if len(vals) else None, "max": round(float(vals.max()), 2) if len(vals) else None, "by_placement_outcome": {}}
        if status_col:
            outcomes = _normal_status(data[status_col])
            for outcome in ("Placed", "Not Placed"):
                group = raw[outcomes.eq(outcome)].dropna()
                values["by_placement_outcome"][outcome] = {"sample_size": int(len(group)), "mean": round(float(group.mean()), 2) if len(group) else None, "median": round(float(group.median()), 2) if len(group) else None}
            group_sizes = {k: v["sample_size"] for k, v in values["by_placement_outcome"].items()}
        sample_size = int(len(vals))
        if sample_size < len(data): limitations.append(f"{len(data) - sample_size} rows have no usable salary value; salary summaries describe recorded values only.")
        return values, sample_size, group_sizes, limitations
    if name == "compare_history":
        previous = history[-1] if history else {}
        placed = facts.get("placement") or {}
        current_salary = _numeric_series(data, _column(data, ("salary",))).dropna() if _column(data, ("salary",)) else pd.Series(dtype=float)
        prior_rate = previous.get("placement_rate")
        prior_salary = previous.get("average_salary")
        current_rate = placed.get("rate_percent")
        current_mean = float(current_salary.mean()) if len(current_salary) else None
        values = {"previous_upload_id": previous.get("upload_id"), "current_upload_id": facts.get("history", {}).get("current_snapshot_upload_id"), "previous_snapshot_date": previous.get("snapshot_date"), "previous_total_students": previous.get("total_students"), "current_total_students": len(data), "previous_placed_students": previous.get("placed_students"), "current_placed_students": placed.get("placed"), "previous_unplaced_students": previous.get("unplaced_students"), "current_unplaced_students": placed.get("not_placed"), "previous_placement_rate_percent": prior_rate, "current_placement_rate_percent": current_rate, "placement_rate_change_pp": round(float(current_rate) - float(prior_rate), 2) if current_rate is not None and prior_rate is not None else None, "previous_average_salary": prior_salary, "current_average_salary": round(current_mean, 2) if current_mean is not None else None, "average_salary_change": round(current_mean - float(prior_salary), 2) if current_mean is not None and prior_salary is not None else None}
        limitations.append("Snapshots are upload-level aggregates; differences may reflect cohort composition as well as changed outcomes.")
        return values, len(data), {}, limitations
    if name == "detect_anomalies":
        values = {"missing_values_by_column": facts["data_quality"]["missing_values_by_column"], "duplicate_identifier_rows": facts["data_quality"]["duplicate_identifier_rows"], "invalid_placement_labels": facts["data_quality"]["invalid_placement_labels"], "rows_examined": len(data)}
        if not _column(data, _ID_NAMES): limitations.append("No recognized student identifier column was available for duplicate detection.")
        if not status_col: limitations.append("No recognized placement status column was available for label validation.")
        return values, len(data), {}, limitations
    if name == "detect_outliers":
        id_col = _column(data, _ID_NAMES)
        fields = [c for c in _numeric_columns(data) if c != id_col]
        results = {}
        total_outliers = 0
        for field in fields:
            vals = _numeric_series(data, field).dropna()
            if len(vals) < 4:
                results[field] = {"sample_size": int(len(vals)), "outlier_count": 0, "status": "insufficient_sample", "method": "1.5×IQR"}
                continue
            q1, q3 = vals.quantile(.25), vals.quantile(.75)
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((vals < low) | (vals > high)).sum())
            total_outliers += count
            results[field] = {"sample_size": int(len(vals)), "lower_bound": round(float(low), 3), "upper_bound": round(float(high), 3), "outlier_count": count, "status": "completed", "method": "1.5×IQR"}
        limitations.append("Values outside 1.5×IQR bounds are statistical flags for review, not proof of data errors.")
        return {"method": "1.5×IQR", "fields": results, "outlier_value_count": total_outliers}, len(data), {}, limitations
    raise ValueError(f"Unsupported analytics tool: {name}")


def execute_analysis_tool(name: str, data: pd.DataFrame, facts: dict[str, Any], history: list[dict[str, Any]], registry: dict[str, dict[str, Any]] | None = None, selection: dict[str, Any] | None = None, round_number: int = 0) -> dict[str, Any]:
    """Execute one registered Python/Pandas tool and return an auditable result."""
    registry = registry or build_tool_registry(data, history)
    if name not in registry:
        raise ValueError(f"Unsupported or unavailable analytics tool: {name}")
    spec = registry[name]
    try:
        missing = [column for column in spec["required_columns"] if column not in data.columns]
        if missing:
            raise ValueError(f"Required columns are unavailable: {', '.join(missing)}")
        values, n, group_sizes, limitations = spec["function"](name, data, facts, history, spec)
        return {"tool": name, "question": (selection or {}).get("question", spec["question"]), "reason": (selection or {}).get("reason", "Selected by deterministic schema-aware fallback."), "priority": (selection or {}).get("priority", "medium"), "selected_by": (selection or {}).get("selected_by", "deterministic_fallback"), "round": round_number, "calculated_values": values, "sample_size": int(n), "group_sizes": group_sizes, "limitations": limitations, "execution_status": "completed"}
    except Exception as exc:
        return {"tool": name, "question": spec["question"], "reason": (selection or {}).get("reason", ""), "priority": (selection or {}).get("priority", "medium"), "selected_by": (selection or {}).get("selected_by", "deterministic_fallback"), "round": round_number, "calculated_values": None, "sample_size": 0, "group_sizes": {}, "limitations": [f"Execution failed: {type(exc).__name__}: {exc}"], "execution_status": "failed"}


def _tool_prompt_specs(registry: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: spec[k] for k in ("name", "description", "required_columns", "question")} for spec in registry.values()]


def _ollama_json(prompt: str, timeout_seconds: int) -> dict[str, Any]:
    import requests

    response = requests.post(
        OLLAMA_BASE_URL.rstrip("/") + "/api/generate",
        json={"model": OLLAMA_MODEL, "stream": False, "format": "json", "options": {"temperature": 0, "num_predict": 256}, "prompt": prompt},
        timeout=(2, timeout_seconds),
    )
    response.raise_for_status()
    parsed = json.loads(response.json().get("response", "{}"))
    if not isinstance(parsed, dict):
        raise ValueError("Ollama response must be a JSON object")
    return parsed


def _llm_plan(context: dict[str, Any], tools: list[dict[str, Any]], completed: list[str] | None = None, limit: int | None = None) -> dict[str, Any]:
    """Request a structured plan; the caller validates every item before use."""
    prompt = (
        "Plan data-aware campus placement analyses. Return JSON only: objective (string), selected_analyses (array of {tool,reason,question,priority}). "
        "Priority must be high, medium, or low. Select only listed tools whose required columns exist; do not calculate facts or invent tools. "
        f"Choose at most {limit or MAX_ANALYTICS_TOOLS}; do not repeat completed tools. Context and tool registry: "
        + json.dumps({"context": context, "tools": tools, "completed": completed or []}, default=str)
    )
    return _ollama_json(prompt, OLLAMA_PLANNING_TIMEOUT_SECONDS)


def _validate_plan(raw: dict[str, Any], registry: dict[str, dict[str, Any]], completed: set[str], limit: int) -> dict[str, Any]:
    if not isinstance(raw, dict) or not isinstance(raw.get("objective"), str) or not raw["objective"].strip():
        raise ValueError("Planner response needs a non-empty objective")
    selected = raw.get("selected_analyses")
    if not isinstance(selected, list):
        raise ValueError("Planner response needs a selected_analyses list")
    if len(selected) > limit:
        raise ValueError("Planner selected more tools than the configured limit")
    seen: set[str] = set()
    validated = []
    for item in selected:
        if not isinstance(item, dict):
            raise ValueError("Each analysis selection must be an object")
        name, reason, question, priority = item.get("tool"), item.get("reason"), item.get("question"), item.get("priority")
        if not isinstance(name, str) or name not in registry:
            raise ValueError(f"Unknown or unavailable tool selected: {name}")
        if name in completed:
            raise ValueError(f"Previously completed tool selected again: {name}")
        if name in seen:
            raise ValueError(f"Duplicate tool selection: {name}")
        if not all(isinstance(v, str) and v.strip() for v in (reason, question)):
            raise ValueError(f"Tool {name} needs a reason and question")
        if priority not in {"high", "medium", "low"}:
            raise ValueError(f"Tool {name} has an invalid priority")
        seen.add(name)
        validated.append({"tool": name, "reason": reason.strip(), "question": question.strip(), "priority": priority})
    return {"objective": raw["objective"].strip(), "selected_analyses": validated}


def _fallback_plan(facts: dict[str, Any], registry: dict[str, dict[str, Any]], completed: set[str], limit: int) -> dict[str, Any]:
    preferred = ["placement_summary", "detect_anomalies", "analyse_specialisation", "analyse_work_experience", "analyse_salary", "compare_history", "analyse_gender", "analyse_degree_type", "detect_outliers"]
    preferred.extend(name for name in registry if name.startswith("academic_"))
    selected = []
    for name in preferred:
        if name in registry and name not in completed and len(selected) < limit:
            spec = registry[name]
            selected.append({"tool": name, "reason": "Selected because the required fields are present and this is a standard placement or data-quality check.", "question": spec["question"], "priority": "high" if name in ("placement_summary", "detect_anomalies") else "medium"})
    return {"objective": "Describe placement outcomes and the most relevant available data patterns.", "selected_analyses": selected}


def _plan(context: dict[str, Any], registry: dict[str, dict[str, Any]], completed: set[str], limit: int) -> tuple[dict[str, Any], str, str]:
    try:
        llm_limit = min(limit, MAX_INITIAL_PLAN_SELECTIONS)
        raw = _llm_plan(context, _tool_prompt_specs(registry), sorted(completed), llm_limit)
        # Accept legacy mocked planner tuples while keeping production output strict.
        legacy_note = ""
        if isinstance(raw, tuple) and len(raw) == 2:
            raw, legacy_note = raw
            if not isinstance(raw, dict):
                raw = {"objective": "", "selected_analyses": raw}
        plan = _validate_plan(raw, registry, completed, llm_limit)
        if not plan["selected_analyses"] and registry and len(completed) == 0:
            raise ValueError("Planner returned no analyses although supported tools are available")
        return plan, "llm", legacy_note or "Ollama selected analyses from the validated registry."
    except Exception as exc:
        plan = _fallback_plan(context, registry, completed, limit)
        chosen = ", ".join(item["tool"] for item in plan["selected_analyses"])
        suffix = f" Schema-aware investigator selected: {chosen}." if chosen else " No supported analyses were available."
        return plan, "deterministic_fallback", f"Deterministic schema-aware fallback used ({type(exc).__name__}: {exc}).{suffix}"


def _llm_review(context: dict[str, Any], tools: list[dict[str, Any]], completed: list[str], limit: int) -> dict[str, Any]:
    prompt = (
        "Review only the calculated tool results and their sample sizes. Do not invent or recompute facts. "
        "Return JSON with review_status (sufficient_evidence or needs_more_investigation), answered_questions (list of strings), important_findings (list of short observations citing tool names), "
        "unanswered_questions (list of strings), additional_tool_names (list of names from the available registry), and reason (string). "
        f"Choose at most {limit} additional tools, none already completed. Context: "
        + json.dumps({"review": context, "available_tools": tools, "completed_tools": completed}, default=str)
    )
    return _ollama_json(prompt, OLLAMA_REVIEW_TIMEOUT_SECONDS)


def _validate_review(raw: dict[str, Any], registry: dict[str, dict[str, Any]], completed: set[str], limit: int) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.get("review_status") not in {"sufficient_evidence", "needs_more_investigation"}:
        raise ValueError("Reviewer response has an invalid review_status")
    for key in ("answered_questions", "important_findings", "unanswered_questions", "additional_tool_names"):
        if not isinstance(raw.get(key), list) or not all(isinstance(x, str) for x in raw[key]):
            raise ValueError(f"Reviewer response needs a {key} list")
    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Reviewer response needs a reason")
    names = raw["additional_tool_names"]
    if len(names) > limit or len(names) != len(set(names)):
        raise ValueError("Reviewer selected too many or duplicate follow-up tools")
    for name in names:
        if name not in registry or name in completed:
            raise ValueError(f"Unknown, unavailable, or repeated follow-up tool: {name}")
    return {"review_status": raw["review_status"], "answered_questions": raw["answered_questions"], "important_findings": raw["important_findings"], "unanswered_questions": raw["unanswered_questions"], "additional_tool_names": names, "reason": reason.strip()}


def _fallback_review(registry: dict[str, dict[str, Any]], completed: set[str], limit: int) -> dict[str, Any]:
    remaining = [name for name in registry if name not in completed]
    selected = remaining[:min(max(0, limit), 1)]
    status = "needs_more_investigation" if selected else "sufficient_evidence"
    return {"review_status": status, "answered_questions": [], "important_findings": [], "unanswered_questions": [registry[name]["question"] for name in selected], "additional_tool_names": selected, "reason": "Deterministic review selected only uncompleted tools supported by the available schema."}


def _compact_review_result(item: dict[str, Any]) -> dict[str, Any]:
    """Keep reviewer context to measured aggregates; never include student rows."""
    compact = {k: item.get(k) for k in ("tool", "question", "sample_size", "execution_status")}
    values = item.get("calculated_values")
    if not isinstance(values, dict):
        compact["calculated_values"] = values
        return compact
    if isinstance(values.get("groups"), list):
        groups = values["groups"]
        ranked = sorted((g for g in groups if g.get("placement_rate_percent") is not None), key=lambda g: g["placement_rate_percent"])
        compact["calculated_values"] = {
            "field": values.get("field"),
            "group_count": len(groups),
            "group_sizes_total": sum(int(g.get("sample_size", 0)) for g in groups),
            "lowest_rate_group": {k: ranked[0].get(k) for k in ("group", "sample_size", "placement_rate_percent")} if ranked else None,
            "highest_rate_group": {k: ranked[-1].get(k) for k in ("group", "sample_size", "placement_rate_percent")} if ranked else None,
        }
    elif "missing_values_by_column" in values:
        missing = values["missing_values_by_column"]
        compact["calculated_values"] = {
            "rows_examined": values.get("rows_examined"),
            "missing_cell_count": sum(missing.values()),
            "columns_with_missing_values": len(missing),
            "columns_with_most_missing": sorted(missing.items(), key=lambda pair: pair[1], reverse=True)[:5],
            "duplicate_identifier_rows": values.get("duplicate_identifier_rows"),
            "invalid_placement_labels": values.get("invalid_placement_labels"),
        }
    elif "fields" in values and "outlier_value_count" in values:
        fields = values["fields"]
        compact["calculated_values"] = {
            "method": values.get("method"),
            "field_count": len(fields),
            "outlier_value_count": values.get("outlier_value_count"),
            "flagged_fields": [(name, detail.get("outlier_count", 0), detail.get("sample_size", 0)) for name, detail in fields.items() if detail.get("outlier_count", 0)][:8],
        }
    else:
        compact["calculated_values"] = values
    return compact


def _successful_upload_snapshots(db_path=None) -> list[dict[str, Any]]:
    """Return one aggregate snapshot per successful upload, ordered by upload."""
    query = """
        SELECT d.*
        FROM daily_analytics AS d
        JOIN upload_history AS u ON u.upload_id=d.upload_id
        WHERE u.upload_status='success'
          AND d.snapshot_id=(SELECT MAX(d2.snapshot_id) FROM daily_analytics AS d2 WHERE d2.upload_id=d.upload_id)
        ORDER BY d.snapshot_id
    """
    with connect(db_path) as conn:
        return [dict(row) for row in conn.execute(query)]


def _make_findings(results: list[dict[str, Any]], facts: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    executed_names = {item.get("tool") for item in results}
    placement = facts.get("placement")
    if placement and placement.get("rate_percent") is not None and "placement_summary" not in executed_names:
        findings.append({"finding": f"Observed placement rate was {placement['rate_percent']:.2f}%.", "evidence": f"{placement['placed']} placed out of {placement['valid_outcomes']} records with recognized outcomes; {placement['not_placed']} not placed.", "sample_size": placement["valid_outcomes"], "interpretation": "This describes the stored records with recognized placement labels.", "limitation": f"{placement['invalid_outcomes']} records had invalid placement labels." if placement["invalid_outcomes"] else "This is a descriptive result for the stored cohort.", "source_tool": "preliminary_placement_summary"})
    if "detect_anomalies" not in executed_names:
        quality = facts["data_quality"]
        findings.append({"finding": "Preliminary data-quality checks were performed.", "evidence": f"{sum(quality['missing_values_by_column'].values())} missing cells, {quality['duplicate_identifier_rows']} duplicate identifier rows, and {quality['invalid_placement_labels']} invalid placement labels across {facts['row_count']} rows.", "sample_size": facts["row_count"], "interpretation": "These counts describe basic completeness and consistency checks.", "limitation": "Duplicate detection is available only when a recognized identifier column exists.", "source_tool": "preliminary_data_quality"})
    for item in results:
        if item["execution_status"] != "completed":
            continue
        name, values, n = item["tool"], item["calculated_values"], item["sample_size"]
        if name == "placement_summary" and values.get("rate_percent") is not None:
            findings.append({"finding": f"Observed placement rate was {values['rate_percent']:.2f}%.", "evidence": f"{values['placed']} placed out of {values['valid_outcomes']} records with recognized outcomes; {values['not_placed']} not placed.", "sample_size": values["valid_outcomes"], "interpretation": "This describes the stored records with recognized placement labels.", "limitation": f"{values['invalid_outcomes']} records had invalid placement labels." if values["invalid_outcomes"] else "This is a descriptive result for the stored cohort.", "source_tool": name})
        elif name in ("analyse_specialisation", "analyse_work_experience", "analyse_gender", "analyse_degree_type"):
            groups = values.get("groups", [])
            valid = [g for g in groups if g.get("placement_rate_percent") is not None]
            if len(valid) >= 2:
                high, low = max(valid, key=lambda g: g["placement_rate_percent"]), min(valid, key=lambda g: g["placement_rate_percent"])
                findings.append({"finding": f"Observed placement rates differed across {values['field']} groups.", "evidence": f"Highest: {high['group']} at {high['placement_rate_percent']:.2f}% ({high['placed']}/{high['sample_size']}); lowest: {low['group']} at {low['placement_rate_percent']:.2f}% ({low['placed']}/{low['sample_size']}).", "sample_size": n, "interpretation": "The difference is an association in this dataset and does not establish causation.", "limitation": "Small groups can produce unstable rates; review group denominators before acting.", "source_tool": name})
        elif name.startswith("academic_"):
            groups = values.get("by_placement_outcome", {})
            a, b = groups.get("Placed"), groups.get("Not Placed")
            if a and b:
                diff = a["mean"] - b["mean"]
                findings.append({"finding": f"Mean {values['field']} differed by placement outcome.", "evidence": f"Placed mean {a['mean']:.2f} (n={a['sample_size']}); not-placed mean {b['mean']:.2f} (n={b['sample_size']}); difference {diff:+.2f}.", "sample_size": n, "interpretation": "This is a descriptive association and does not establish that scores caused placement outcomes.", "limitation": "Other student, employer, and cohort factors are not controlled in this comparison.", "source_tool": name})
        elif name == "analyse_salary" and values.get("count"):
            findings.append({"finding": "Recorded salary distribution summary.", "evidence": f"Mean {values['mean']:,.2f}; median {values['median']:,.2f}; recorded salary values n={values['count']}.", "sample_size": values["count"], "interpretation": "Salary statistics describe records with a usable salary value.", "limitation": "Salary may be missing for not-placed students, so this does not describe the entire cohort.", "source_tool": name})
        elif name == "compare_history" and values.get("placement_rate_change_pp") is not None:
            findings.append({"finding": "Placement rate changed relative to the previous upload snapshot.", "evidence": f"Previous {values['previous_placement_rate_percent']:.2f}%; current {values['current_placement_rate_percent']:.2f}%; change {values['placement_rate_change_pp']:+.2f} percentage points.", "sample_size": n, "interpretation": "This compares upload-level aggregates.", "limitation": "Cohort composition may differ between uploads; the change is not necessarily a within-student change.", "source_tool": name})
        elif name == "detect_anomalies":
            q = values
            findings.append({"finding": "Data-quality checks were performed.", "evidence": f"{sum(q['missing_values_by_column'].values())} missing cells, {q['duplicate_identifier_rows']} duplicate identifier rows, and {q['invalid_placement_labels']} invalid placement labels across {q['rows_examined']} rows.", "sample_size": q["rows_examined"], "interpretation": "These counts indicate potential data-quality review areas.", "limitation": "Duplicate detection requires a recognized identifier field.", "source_tool": name})
        elif name == "detect_outliers":
            flagged = values.get("outlier_value_count", 0)
            findings.append({"finding": f"The 1.5×IQR scan flagged {flagged} numeric values for review.", "evidence": "; ".join(f"{field}: {detail.get('outlier_count', 0)} of {detail.get('sample_size', 0)}" for field, detail in values.get("fields", {}).items()), "sample_size": n, "interpretation": "Statistical outlier flags are candidates for review.", "limitation": "An outlier is not necessarily an error or an unusual placement outcome.", "source_tool": name})
    return findings


def _make_recommendations(results: list[dict[str, Any]], findings: list[dict[str, Any]]) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []
    for item in results:
        if item["execution_status"] != "completed":
            continue
        name, values = item["tool"], item["calculated_values"]
        if name in ("analyse_specialisation", "analyse_work_experience", "analyse_gender", "analyse_degree_type"):
            groups = values.get("groups", [])
            usable = [g for g in groups if g["sample_size"] >= 5 and g["placement_rate_percent"] is not None]
            if len(usable) >= 2:
                high, low = max(usable, key=lambda g: g["placement_rate_percent"]), min(usable, key=lambda g: g["placement_rate_percent"])
                gap = high["placement_rate_percent"] - low["placement_rate_percent"]
                if gap >= 15:
                    recommendations.append({"recommendation": f"Review whether placement preparation and employer access are comparable across {values['field']} groups.", "evidence": f"Observed rates were {high['placement_rate_percent']:.2f}% for {high['group']} (n={high['sample_size']}) and {low['placement_rate_percent']:.2f}% for {low['group']} (n={low['sample_size']}); this association does not establish cause."})
        elif name == "detect_anomalies":
            q = values
            high_missing = [(col, count) for col, count in q["missing_values_by_column"].items() if q["rows_examined"] and count / q["rows_examined"] >= .05]
            if high_missing:
                col, count = max(high_missing, key=lambda pair: pair[1])
                recommendations.append({"recommendation": f"Review collection and validation for {col} before using it for subgroup comparisons.", "evidence": f"{count} of {q['rows_examined']} rows ({count / q['rows_examined']:.1%}) are missing this field."})
            if q["duplicate_identifier_rows"] or q["invalid_placement_labels"]:
                recommendations.append({"recommendation": "Reconcile flagged identifiers and placement labels with the source upload before relying on affected summaries.", "evidence": f"The checks found {q['duplicate_identifier_rows']} duplicate identifier rows and {q['invalid_placement_labels']} invalid placement labels."})
        elif name == "detect_outliers" and values.get("outlier_value_count", 0):
            recommendations.append({"recommendation": "Review the flagged numeric values against the source records before excluding or correcting them.", "evidence": f"The 1.5×IQR scan flagged {values['outlier_value_count']} values; statistical flags alone do not prove errors."})
    # Keep one action per distinct evidence basis.
    unique = []
    seen = set()
    for item in recommendations:
        key = item["recommendation"]
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _report_limitations(data: pd.DataFrame, facts: dict[str, Any], results: list[dict[str, Any]]) -> list[str]:
    limitations = ["The report describes stored records and is not a causal analysis."]
    if not facts.get("history", {}).get("previous_snapshot_available"):
        limitations.append("No earlier upload snapshot was available for historical comparison.")
    if not _column(data, _STATUS_NAMES):
        limitations.append("No recognized placement outcome column was available; placement-specific analyses were omitted.")
    for result in results:
        limitations.extend(result.get("limitations", []))
    return list(dict.fromkeys(limitations))


def run_analytics(upload_id: int | None = None, db_path=None, automatic: bool = False) -> dict[str, Any]:
    data = frame(db_path)
    snapshots = _successful_upload_snapshots(db_path)
    current_snapshot = next((item for item in reversed(snapshots) if item.get("upload_id") == upload_id), None) if upload_id is not None else (snapshots[-1] if snapshots else None)
    history = [item for item in snapshots if current_snapshot and item.get("upload_id") != current_snapshot.get("upload_id")]
    if current_snapshot:
        history = [item for item in history if item.get("snapshot_id", 0) < current_snapshot.get("snapshot_id", 0)]
    current_upload_id = current_snapshot.get("upload_id") if current_snapshot else upload_id
    previous_upload_id = history[-1].get("upload_id") if history else None
    facts = _base_facts(data, history)
    facts["history"]["current_snapshot_upload_id"] = current_upload_id
    facts["history"]["previous_snapshot_upload_id"] = previous_upload_id
    registry = build_tool_registry(data, history)
    tool_budget = min(MAX_ANALYTICS_TOOLS, len(registry))
    context = {"schema": facts["schema"], "row_count": facts["row_count"], "numeric_columns": facts["numeric_columns"], "categorical_columns": facts["categorical_columns"], "placement_summary": facts["placement"], "data_quality": facts["data_quality"], "historical_data": facts["history"]}
    initial_plan, planner_mode, planner_note = _plan(context, registry, set(), tool_budget)
    objective = initial_plan["objective"]
    planned = [{**item, "selected_by": planner_mode, "round": 0} for item in initial_plan["selected_analyses"]]
    results = [execute_analysis_tool(item["tool"], data, facts, history, registry, item, 0) for item in planned]
    completed = {item["tool"] for item in results}
    review_history: list[dict[str, Any]] = []
    reviewer_used = False
    review_sources: set[str] = set()
    reviewed_result_count = 0
    fallback_reasons = [] if planner_mode == "llm" else [planner_note]
    llm_available_for_review = planner_mode == "llm"

    for followup_round in range(1, max(0, MAX_ANALYTICS_INVESTIGATIONS) + 1):
        remaining = min(tool_budget - len(completed), MAX_ANALYTICS_TOOLS - len(completed))
        remaining = max(0, remaining)
        review_context = {
            "objective": objective,
            "schema": facts["schema"],
            "placement_summary": facts["placement"],
            "data_quality": facts["data_quality"],
            "historical_data": facts["history"],
            "executed_analyses": [_compact_review_result(item) for item in results[reviewed_result_count:]],
            "completed_tools": sorted(completed),
            "previous_review": review_history[-1] if review_history else None,
            "followup_round": followup_round,
        }
        remaining_tools = [spec for name, spec in registry.items() if name not in completed]
        if remaining <= 0:
            review = {"review_status": "sufficient_evidence", "answered_questions": [], "important_findings": [], "unanswered_questions": [], "additional_tool_names": [], "reason": "The maximum analytics tool budget has been reached."}
            review_source = "deterministic_fallback"
        elif llm_available_for_review:
            try:
                raw_review = _llm_review(review_context, _tool_prompt_specs({spec["name"]: spec for spec in remaining_tools}), sorted(completed), remaining)
                review = _validate_review(raw_review, registry, completed, remaining)
                reviewer_used = True
                review_source = "llm"
            except Exception as exc:
                review = _fallback_review(registry, completed, remaining)
                review_source = "deterministic_fallback"
                fallback_reasons.append(f"Review fallback used ({type(exc).__name__}: {exc}).")
                llm_available_for_review = False
        else:
            review = _fallback_review(registry, completed, remaining)
            review_source = "deterministic_fallback"
        # Reviewer observations are never used as factual report claims; final
        # findings are regenerated exclusively from tool-calculated values.
        review_history.append({**{k: v for k, v in review.items() if k != "important_findings"}, "selected_by": review_source, "round": followup_round})
        review_sources.add(review_source)
        reviewed_result_count = len(results)
        if review["review_status"] != "needs_more_investigation" or not review["additional_tool_names"] or remaining <= 0:
            break
        followup_items = []
        for name in review["additional_tool_names"]:
            if name in completed:
                continue
            spec = registry[name]
            item = {"tool": name, "reason": review["reason"], "question": spec["question"], "priority": "medium", "selected_by": review_source, "round": followup_round}
            planned.append(item)
            followup_items.append(item)
            completed.add(name)
        if not followup_items:
            break
        results.extend(execute_analysis_tool(item["tool"], data, facts, history, registry, item, followup_round) for item in followup_items)
        if review_source == "deterministic_fallback":
            llm_available_for_review = False

    findings = _make_findings(results, facts)
    recommendations = _make_recommendations(results, findings)
    timeout_fallback = planner_mode != "llm" and any("timeout" in reason.lower() or "readtimeout" in reason.lower() or "connecttimeout" in reason.lower() for reason in fallback_reasons)
    if planner_mode == "llm":
        review_mode = "llm" if review_sources == {"llm"} else "deterministic_fallback" if "deterministic_fallback" in review_sources and "llm" not in review_sources else "mixed"
        execution_mode = {"llm": "llm_planning_llm_review", "deterministic_fallback": "llm_planning_deterministic_review", "mixed": "llm_planning_mixed_review"}[review_mode]
    else:
        review_mode = "deterministic_fallback"
        execution_mode = "llm_timeout_fallback" if timeout_fallback else "deterministic_planning_review"
    failed = sum(item["execution_status"] == "failed" for item in results)
    report_status = "failed" if not results or failed == len(results) else "completed_with_warnings" if failed else "completed"
    report = {
        "schema_version": 2,
        "kind": "Autonomous analytics",
        "trigger": "automatic upload" if automatic else "manual",
        "status": report_status,
        "execution_mode": execution_mode,
        "llm": {"configured_model": OLLAMA_MODEL, "planning_used": planner_mode == "llm", "review_used": reviewer_used, "review_mode": review_mode, "review_fallback_used": "deterministic_fallback" in review_sources, "fallback_reasons": fallback_reasons},
        "objective": objective,
        "executive_summary": f"Analysis covered {facts['row_count']} active student records." + (f" The observed placement rate was {facts['placement']['rate_percent']:.2f}%." if facts.get("placement") and facts["placement"].get("rate_percent") is not None else " Placement rate could not be calculated from the available fields."),
        "calculated_facts": facts,
        "analysis_plan": planned,
        "executed_analyses": results,
        "review_history": review_history,
        # Kept for compatibility with reports and UI created before schema v2.
        "investigations": results,
        "follow_up_investigations": [x for x in results if x["round"] > 0],
        "findings": findings,
        "recommendations": recommendations,
        "limitations": _report_limitations(data, facts, results),
        "planner_note": planner_note,
        "execution_summary": {"planned": len(planned), "completed": len(results) - failed, "failed": failed, "follow_up_rounds": len(review_history)},
    }
    with connect(db_path) as conn:
        conn.execute("INSERT INTO analytics_reports(upload_id,generated_at,report_content,status) VALUES(?,?,?,?)", (upload_id, datetime.now(timezone.utc).isoformat(), json.dumps(report, default=str), report["status"]))
    return report


def latest_report(db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM analytics_reports ORDER BY report_id DESC LIMIT 1").fetchone()
    if not row:
        return None
    # Older JSON reports are still returned as-is and remain displayable.
    report = json.loads(row["report_content"])
    report.setdefault("report_id", row["report_id"])
    return report
