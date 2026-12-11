from services.analytics_service import run_analytics
class AutonomousAnalyticsAgent:
    def run(self, upload_id=None, **kwargs): return run_analytics(upload_id, **kwargs)
