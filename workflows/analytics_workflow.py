from services.analytics_service import run_analytics
def execute(upload_id=None, **kwargs): return run_analytics(upload_id, **kwargs)
