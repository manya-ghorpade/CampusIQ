from services.search_service import search_students


class StudentSearchAgent:
    """Phase 3 search interface used by the existing supervisor workflow."""

    def search(self, query="", filters=None, **kwargs):
        kwargs.setdefault("include_metadata", True)
        return search_students(query=query, filters=filters, **kwargs)
