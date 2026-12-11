from services.search_service import search_students
class StudentSearchAgent:
    def search(self, query="", filters=None, **kwargs): return search_students(query, filters, **kwargs)
