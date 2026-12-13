"""Natural-language student search with validated, parameterized SQLite filters."""

from __future__ import annotations

import json
import re
from typing import Any

from config.settings import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_SEARCH_TIMEOUT_SECONDS
from database.db import connect, initialize

SEARCH_OPERATORS = {"eq", "contains", "gt", "gte", "lt", "lte", "between"}
_BASE_FIELDS = {"student_id", "student_name", "placement_status", "specialisation", "work_experience", "salary", "created_at", "updated_at", "is_active"}
_META_FIELDS = {"payload"}
_STOPWORDS = {"find", "show", "all", "the", "students", "student", "who", "with", "have", "has", "is", "are", "and", "or", "to", "based", "on", "of", "in", "from", "that", "have", "a", "an", "please", "me", "get", "list", "count", "top", "most", "least", "between", "above", "over", "greater", "than", "less", "below", "under", "at", "more", "high", "higher", "score", "scores", "marks", "mark", "percentage", "percent", "placed", "placement", "experience", "work", "salary", "specialisation", "specialization"}


def _field_key(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_-]+", " ", value.strip().lower()))


def _json_path(field: str) -> str:
    # The path is bound as a SQL value; it is never interpolated into SQL text.
    return chr(36) + chr(46) + json.dumps(field, ensure_ascii=False)


def _schema(conn) -> tuple[set[str], set[str]]:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(students)")}
    fields = set(columns) - _META_FIELDS
    numeric = {name for name, kind in ((row["name"], row["type"].upper()) for row in conn.execute("PRAGMA table_info(students)")) if any(x in kind for x in ("INT", "REAL", "NUM", "DEC"))}
    # Discover source fields from payload keys without sending record values to Ollama.
    try:
        for row in conn.execute("SELECT DISTINCT j.key, j.type FROM students AS s, json_each(s.payload) AS j WHERE s.is_active=1"):
            fields.add(str(row["key"]))
            if row["type"] in {"integer", "real"}:
                numeric.add(str(row["key"]))
    except Exception:
        # Compatibility with SQLite builds without JSON1. Only schema keys/types
        # are retained; the actual student values are still queried in SQLite.
        for row in conn.execute("SELECT payload FROM students WHERE is_active=1"):
            try:
                for key, value in json.loads(row["payload"]).items():
                    fields.add(str(key))
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        numeric.add(str(key))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
    numeric -= {"is_active"}
    return fields, numeric


def _prompt(query: str, fields: set[str], numeric_fields: set[str]) -> str:
    aliases = {name: target for name, target in _field_aliases(fields).items() if name != _field_key(target)}
    schema = {"fields": sorted(fields), "numeric_fields": sorted(numeric_fields), "supported_field_aliases": aliases}
    return (
        "Convert the user's campus student search into JSON filters only. Never write SQL or code. "
        "Return an object with filters (array of {field,op,value}), logical_operator (AND or OR), "
        "action (list or count), sort_by (an exact available field or null), sort_order (ASC or DESC), "
        "and limit (integer 1..1000). Operators: eq, contains, gt, gte, lt, lte, between. "
        "Use exact field names from the schema. Numeric operators require numeric fields; between value is [low,high]. "
        "For placement status use the actual available status field and values Placed or Not Placed. "
        "For work experience use the available work field and its stored values (usually Yes or No). "
        "Use OR only when the user asks for alternatives; otherwise AND. Count intent uses action=count. "
        "A top-N request sets sort_by, sort_order, and limit=N. If a requested concept cannot be mapped to a listed field, return no filter for that concept. "
        f"Schema: {json.dumps(schema, ensure_ascii=False)}. User request: {query[:2000]}"
    )


def _interpret_with_llm(query: str, fields: set[str], numeric_fields: set[str] | None = None) -> dict[str, Any] | None:
    """Ask Ollama for structured filter data; the model never returns SQL."""
    import requests

    base = OLLAMA_BASE_URL.rstrip("/")
    response = requests.post(
        base + "/api/generate",
        json={"model": OLLAMA_MODEL, "stream": False, "format": "json", "options": {"temperature": 0, "num_predict": 320}, "prompt": _prompt(query, fields, numeric_fields or set())},
        timeout=(2, OLLAMA_SEARCH_TIMEOUT_SECONDS),
    )
    response.raise_for_status()
    payload = json.loads(response.json().get("response", "{}"))
    if not isinstance(payload, dict) or not isinstance(payload.get("filters"), list):
        return None
    if len(payload["filters"]) > 8:
        return None
    return payload


def _field_aliases(fields: set[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for field in sorted(fields):
        label = field.replace("_", " ").lower()
        aliases.setdefault(_field_key(label), field)
        if label.endswith(" p"):
            stem = label[:-2]
            for alias in (stem + " marks", stem + " percentage", stem + " percent"):
                aliases.setdefault(_field_key(alias), field)
    if "etest_p" in fields:
        for alias in ("employability score", "employability scores", "employability test score", "employment test score", "e-test score", "employability test"):
            aliases[_field_key(alias)] = "etest_p"
    if "degree_p" in fields:
        for alias in ("degree marks", "degree percentage", "degree percent", "degree score"):
            aliases[_field_key(alias)] = "degree_p"
    for field in sorted(fields):
        if field.lower() in {"status", "placement_status"}:
            aliases.setdefault("placement status", "placement_status" if "placement_status" in fields else field)
        if field.lower() in {"specialisation", "specialization"}:
            aliases.setdefault("specialisation", field)
            aliases.setdefault("specialization", field)
    if "workex" in fields:
        aliases["work experience"] = "workex"
    elif "work_experience" in fields:
        aliases["work experience"] = "work_experience"
    return aliases


def _resolve_field(field: Any, fields: set[str]) -> str | None:
    if not isinstance(field, str):
        return None
    if field in fields:
        return field
    return _field_aliases(fields).get(_field_key(field))


def _rules_interpret(query: str, fields: set[str], numeric_fields: set[str]) -> dict[str, Any]:
    """Generic schema-driven fallback for common comparison and filter language."""
    text = query.lower()
    aliases = _field_aliases(fields)
    filters: list[dict[str, Any]] = []

    def add(field: str, op: str, value: Any) -> None:
        if field in fields and not any(f["field"] == field for f in filters):
            filters.append({"field": field, "op": op, "value": value})

    status_field = next((aliases[x] for x in ("status", "placement status") if x in aliases), None)
    if status_field:
        if re.search(r"\b(not placed|unplaced)\b", text):
            add(status_field, "eq", "Not Placed")
        elif re.search(r"\bplaced\b", text):
            add(status_field, "eq", "Placed")

    # Identify schema fields from their names and semantic aliases; no query is hardcoded.
    candidates = sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True)
    selected_fields: list[tuple[int, str]] = []
    for alias, field in candidates:
        if field in numeric_fields and re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text):
            selected_fields.append((text.find(alias), field))
    if "employability" in text:
        score = next((x for x in fields if x.lower() in {"etest_p", "employability_test_score"}), None)
        if score and score in numeric_fields:
            selected_fields.append((text.find("employability"), score))
    for field in sorted({field for _, field in selected_fields}):
        aliases_for_field = [alias for alias, target in candidates if target == field]
        locations = [text.find(alias) for alias in aliases_for_field if alias in text]
        start = min(locations) if locations else 0
        segment = text[start:]
        between = re.search(r"\bbetween\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)", segment)
        if between:
            add(field, "between", [float(between.group(1)), float(between.group(2))])
            continue
        match = re.search(r"(?:\b(above|over|greater than|more than|at least|below|under|less than|at most)\b|(>=|<=|>|<))\s*\$?\s*(-?\d+(?:\.\d+)?)", segment)
        if match:
            word, number = match.group(1) or match.group(2), float(match.group(3))
            op = "gte" if word in {"at least", ">="} else "lte" if word in {"at most", "<="} else "gt" if word in {"above", "over", "greater than", "more than", ">"} else "lt"
            add(field, op, number)
        elif re.search(r"\b(high|highly|strong)\b", text) and (field.lower().endswith("_p") or "score" in field.lower()):
            # For percentage/score fields, the transparent deterministic
            # interpretation of "high" is 70 or above.
            add(field, "gte", 70)

    work_field = next((name for name in ("workex", "work_experience", "work experience") if name in fields), None)
    if work_field and re.search(r"\b(work experience|workex)\b", text):
        if re.search(r"\b(no|without|never)\s+(work experience|workex)\b|\bwithout work experience\b", text):
            add(work_field, "eq", "No")
        elif re.search(r"\b(with|has|have)\s+(work experience|workex)\b|\bwork experience\b", text):
            add(work_field, "eq", "Yes")

    for label in ("specialisation", "specialization"):
        field = aliases.get(label)
        if field and label in text:
            match = re.search(r"(?:from|in)\s+([\w& -]+?)(?:\s+(?:who|with|and|having|where)\b|$)", query, re.I)
            if match:
                value = match.group(1).strip(" .?!")
                value = re.sub(r"\b(?:specialisation|specialization)$", "", value, flags=re.I).strip()
                if value:
                    add(field, "contains", value)
            break

    sort_by = None
    if any(x in text for x in ("top ", "highest", "rank", "best")):
        if "employability" in text:
            sort_by = next((x for x in fields if x.lower() in {"etest_p", "employability_test_score"}), None)
        if sort_by is None:
            sort_by = next((field for _, field in selected_fields), None)
    n_match = re.search(r"\btop\s+(\d+)\b", text)
    limit = min(1000, max(1, int(n_match.group(1)))) if n_match else 500
    return {"filters": filters, "logical_operator": "OR" if re.search(r"\bor\b", text) else "AND", "action": "count" if re.search(r"\b(count|how many|number of)\b", text) else "list", "sort_by": sort_by, "sort_order": "DESC" if sort_by else "ASC", "limit": limit}


def _validate_plan(raw: Any, fields: set[str], numeric_fields: set[str]) -> dict[str, Any]:
    if isinstance(raw, list):  # compatibility with Phase 1/2 tests and older callers
        raw = {"filters": raw}
    if not isinstance(raw, dict) or not isinstance(raw.get("filters", []), list):
        raise ValueError("Search interpretation must contain a filters list.")
    filters = raw.get("filters", [])
    if len(filters) > 8:
        raise ValueError("A search can contain no more than eight filters.")
    validated = []
    for item in filters:
        if not isinstance(item, dict):
            raise ValueError("Each search filter must be an object.")
        requested_field = item.get("field")
        field = _resolve_field(requested_field, fields)
        op = item.get("op", item.get("operator"))
        op = {"=": "eq", "==": "eq", ">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}.get(op, op)
        value = item.get("value")
        if field is None:
            raise ValueError(f"Field '{requested_field}' is unavailable in this dataset.")
        if op not in SEARCH_OPERATORS:
            raise ValueError(f"Unsupported search operator: {op}")
        if value is None or isinstance(value, (dict, list)) and op != "between":
            raise ValueError(f"Filter value for '{field}' is invalid.")
        if op in {"gt", "gte", "lt", "lte", "between"}:
            if field not in numeric_fields:
                raise ValueError(f"Field '{field}' is not numeric and cannot use {op}.")
            try:
                if op == "between":
                    if not isinstance(value, (list, tuple)) or len(value) != 2:
                        raise ValueError("A between filter needs [lower, upper].")
                    value = [float(value[0]), float(value[1])]
                    if value[0] > value[1]:
                        raise ValueError("A between filter's lower bound must not exceed its upper bound.")
                else:
                    value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Filter value for '{field}' must be numeric.") from exc
        elif not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"Filter value for '{field}' must be a scalar.")
        validated.append({"field": field, "op": op, "value": value})

    logical = str(raw.get("logical_operator", "AND")).upper()
    if logical not in {"AND", "OR"}:
        raise ValueError("logical_operator must be AND or OR.")
    action = str(raw.get("action", "list")).lower()
    action = {"search": "list", "results": "list", "records": "list"}.get(action, action)
    if action not in {"list", "count"}:
        raise ValueError("action must be list or count.")
    requested_sort = raw.get("sort_by")
    if isinstance(requested_sort, str) and requested_sort.strip().lower() in {"", "none", "null"}:
        requested_sort = None
    sort_by = _resolve_field(requested_sort, fields) if requested_sort is not None else None
    if requested_sort is not None and sort_by is None:
        raise ValueError(f"Sort field '{requested_sort}' is unavailable in this dataset.")
    order = str(raw.get("sort_order") or "ASC").strip().upper()
    order = {"ASCENDING": "ASC", "DESCENDING": "DESC", "NONE": "ASC", "NULL": "ASC"}.get(order, order)
    if order not in {"ASC", "DESC"}:
        raise ValueError("sort_order must be ASC or DESC.")
    try:
        limit = int(raw.get("limit", 500))
    except (TypeError, ValueError) as exc:
        raise ValueError("Search limit must be an integer.") from exc
    if not 1 <= limit <= 1000:
        raise ValueError("Search limit must be between 1 and 1000.")
    return {"filters": validated, "logical_operator": logical, "action": action, "sort_by": sort_by, "sort_order": order, "limit": limit}


def _interpret_search(query: str, fields: set[str], numeric_fields: set[str]) -> tuple[dict[str, Any], str]:
    try:
        raw = _interpret_with_llm(query, fields, numeric_fields)
        if raw is not None:
            # Preserve the legacy structured-filter mock interface.
            return _apply_query_intent(_validate_plan(raw, fields, numeric_fields), query, fields, numeric_fields), "llm"
    except ValueError as exc:
        # Invalid names/operators must never be executed or silently widened.
        if "unavailable" in str(exc).lower() or "unsupported" in str(exc).lower():
            raise
    except Exception:
        pass
    return _apply_query_intent(_validate_plan(_rules_interpret(query, fields, numeric_fields), fields, numeric_fields), query, fields, numeric_fields), "deterministic_fallback"


def _apply_query_intent(plan: dict[str, Any], query: str, fields: set[str], numeric_fields: set[str]) -> dict[str, Any]:
    """Enforce explicit top-N semantics after all model fields have been validated."""
    top = re.search(r"\btop\s+(\d+)\b", query, re.I)
    if top and re.search(r"employability|employment\s+test", query, re.I):
        target = _resolve_field("employability score", fields)
        if target is None or target not in numeric_fields:
            raise ValueError("An available numeric employability score field is required for this top-N search.")
        plan = dict(plan)
        plan["sort_by"] = target
        plan["sort_order"] = "DESC"
        plan["action"] = "list"
        plan["limit"] = min(1000, int(top.group(1)))
        explicit_filter = re.search(
            r"\b(?:not placed|unplaced|placed|with work experience|without work experience|above|over|greater than|more than|at least|below|under|less than|at most|between)\b|(?:>=|<=|>|<)|\bfrom\s+\w+",
            query,
            re.I,
        )
        if not explicit_filter:
            # Some models fabricate a trivial score > 0 condition for a ranking
            # request. A pure top-N request means rank the whole active cohort.
            plan["filters"] = []
    return plan


def _expression(field: str) -> tuple[str, list[Any]]:
    if field in _BASE_FIELDS:
        # Identifiers are selected only from a fixed, explicit allowlist.
        return f'"{field}"', []
    return "json_extract(payload, ?)", [_json_path(field)]


def _compile_filter(item: dict[str, Any]) -> tuple[str, list[Any]]:
    field, op, value = item["field"], item["op"], item["value"]
    expr, parameters = _expression(field)
    if op == "eq":
        clause = f"lower(CAST({expr} AS TEXT)) = lower(?)"
        parameters.append(str(value))
    elif op == "contains":
        clause = f"instr(lower(CAST({expr} AS TEXT)), lower(?)) > 0"
        parameters.append(str(value))
    elif op == "between":
        clause = f"CAST({expr} AS REAL) BETWEEN ? AND ?"
        parameters.extend(value)
    else:
        sql_op = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[op]
        clause = f"CAST({expr} AS REAL) {sql_op} ?"
        parameters.append(value)
    return clause, parameters


def _compile_sort(field: str) -> tuple[str, list[Any]]:
    expr, params = _expression(field)
    return f"{expr}", params


def _keyword_terms(query: str) -> list[str]:
    return [word for word in re.findall(r"[\w&.-]+", query) if len(word) > 2 and word.lower() not in _STOPWORDS and not re.fullmatch(r"\d+(?:\.\d+)?", word)]


def _run_query(conn, plan: dict[str, Any], fields: set[str], query: str = "") -> tuple[int, list[dict[str, Any]]]:
    clauses, params = [], []
    for item in plan["filters"]:
        clause, values = _compile_filter(item)
        clauses.append(clause)
        params.extend(values)
    if not clauses and query.strip() and plan["action"] != "count" and not plan["sort_by"]:
        terms = _keyword_terms(query)
        if not terms and not re.search(r"\b(all|every)\b", query, re.I):
            return 0, []
        for term in terms:
            clauses.append("instr(lower(CAST(payload AS TEXT)), lower(?)) > 0")
            params.append(term)
    where = f" {plan['logical_operator']} ".join(f"({clause})" for clause in clauses) if clauses else "1=1"
    count_row = conn.execute(f"SELECT COUNT(*) AS n FROM students WHERE is_active=1 AND {where}", params).fetchone()
    total = int(count_row["n"])
    if plan["action"] == "count":
        return total, []

    select_params = list(params)
    if plan["sort_by"]:
        sort_expr, sort_params = _compile_sort(plan["sort_by"])
        order_by = f"{sort_expr} {plan['sort_order']}, student_id ASC"
        select_params.extend(sort_params)
    else:
        order_by = "student_id ASC"
    select_params.append(plan["limit"])
    sql = f"SELECT student_id,student_name,placement_status,specialisation,work_experience,salary,payload,updated_at FROM students WHERE is_active=1 AND {where} ORDER BY {order_by} LIMIT ?"
    rows = conn.execute(sql, select_params).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        try:
            source = json.loads(item.pop("payload"))
        except (TypeError, json.JSONDecodeError):
            source = {}
            item.pop("payload", None)
        # Source upload fields take precedence, preserving fields such as status/workex.
        result = {**item, **source}
        work_value = source.get("workex")
        if work_value is None:
            work_value = source.get("work_experience", item.get("work_experience"))
        if work_value is not None:
            result["work_experience"] = work_value
        name_value = next((source.get(key) for key in ("student_name", "name", "student name") if source.get(key) not in (None, "")), item.get("student_name"))
        if name_value in (None, ""):
            # The source cohort may not contain names; do not expose a null-only
            # display field or manufacture a value from the identifier.
            result.pop("student_name", None)
        else:
            result["student_name"] = name_value
        results.append(result)
    return total, results


def search_students(query: str = "", filters: list[dict[str, Any]] | None = None, db_path=None, limit: int = 500, include_metadata: bool = False):
    """Search active students. Optional metadata adds count and interpretation details."""
    initialize(db_path)
    with connect(db_path) as conn:
        fields, numeric_fields = _schema(conn)
        if filters is not None:
            plan = _validate_plan({"filters": filters, "limit": limit}, fields, numeric_fields)
            source = "structured_filters"
        elif query.strip():
            plan, source = _interpret_search(query, fields, numeric_fields)
            # An explicit caller limit remains a hard upper bound.
            plan["limit"] = min(plan["limit"], max(1, min(int(limit), 1000)))
        else:
            plan = _validate_plan({"filters": [], "limit": limit}, fields, numeric_fields)
            source = "unfiltered"
        total, results = _run_query(conn, plan, fields, query)
    if include_metadata:
        return {"results": results, "total": total, "action": plan["action"], "filters": plan["filters"], "logical_operator": plan["logical_operator"], "sort_by": plan["sort_by"], "sort_order": plan["sort_order"], "limit": plan["limit"], "interpretation_source": source}
    return results


def interpret_query(query: str, columns: set[str] | list[str]) -> list[dict[str, Any]]:
    """Backward-compatible helper returning only filters for older callers."""
    fields = set(columns)
    raw = _rules_interpret(query, fields, fields)
    return raw["filters"]
