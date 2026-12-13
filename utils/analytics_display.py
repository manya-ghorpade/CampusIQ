"""Presentation helpers for analytics reports, including legacy report support."""


def analytics_status_label(report: dict) -> str:
    status = report.get("status")
    mode = report.get("execution_mode")
    llm = report.get("llm") if isinstance(report.get("llm"), dict) else {}

    if status in {"failed", "error"}:
        label = "Failed analytics execution"
    elif mode == "llm_planning_llm_review":
        label = "Completed with LLM planning and LLM review"
    elif mode == "llm_planning_deterministic_review":
        label = "Completed with LLM planning and deterministic review"
    elif mode == "llm_planning_mixed_review":
        label = "Completed with LLM planning and mixed LLM/deterministic review"
    elif mode == "llm_timeout_fallback":
        label = "Completed with deterministic fallback after an Ollama timeout"
    elif mode == "deterministic_planning_review":
        label = "Completed with deterministic planning and review"
    elif "planning_used" in llm or "review_used" in llm:
        reasons = " ".join(str(x) for x in llm.get("fallback_reasons", []))
        if not llm.get("planning_used") and any(word in reasons.lower() for word in ("timeout", "readtimeout", "connecttimeout")):
            label = "Completed with deterministic fallback after an Ollama timeout"
        elif llm.get("planning_used"):
            label = "Completed with LLM planning and " + ("LLM review" if llm.get("review_used") else "deterministic review")
        else:
            label = "Completed with deterministic planning and review"
    elif mode in {"llm_assisted", "mixed_fallback", "deterministic_fallback"}:
        # Legacy modes were ambiguous about planner and reviewer provenance.
        label = "Completed — legacy report; exact LLM execution mode was not recorded"
    else:
        label = "Legacy report — LLM execution mode was not recorded"

    if status == "completed_with_warnings":
        label += " (completed with warnings)"
    return label
