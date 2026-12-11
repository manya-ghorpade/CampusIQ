from services.analytics_service import latest_report, run_analytics
class AutonomousAnalyticsAgent:
    def run(self, upload_id=None, **kwargs): return run_analytics(upload_id, **kwargs)
    def latest(self, **kwargs): return latest_report(**kwargs)
