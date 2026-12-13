"""Small Streamlit state helpers for student search feedback."""


def clear_student_search_state(session_state) -> None:
    """Remove prior results and their metadata before a new search attempt."""
    session_state.pop("search_results", None)
    session_state.pop("search_metadata", None)


def run_student_search_attempt(session_state, search_callable, *args, **kwargs):
    """Clear stale feedback, then invoke a new search attempt."""
    clear_student_search_state(session_state)
    return search_callable(*args, **kwargs)
