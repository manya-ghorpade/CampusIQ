from agents.supervisor import run_workflow


def execute(upload_id=None, **kwargs):
    """Run analytics through the same central graph used by Streamlit."""
    return run_workflow("analytics", upload_id=upload_id, **kwargs)
