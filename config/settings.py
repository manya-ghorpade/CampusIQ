import os
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", ROOT / "data" / "placement.db"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_PLANNING_TIMEOUT_SECONDS = max(1, min(int(os.getenv("OLLAMA_PLANNING_TIMEOUT_SECONDS", "45")), 120))
OLLAMA_REVIEW_TIMEOUT_SECONDS = max(1, min(int(os.getenv("OLLAMA_REVIEW_TIMEOUT_SECONDS", "30")), 120))
OLLAMA_SEARCH_TIMEOUT_SECONDS = max(1, min(int(os.getenv("OLLAMA_SEARCH_TIMEOUT_SECONDS", "20")), 120))
MAX_ANALYTICS_INVESTIGATIONS = max(0, min(int(os.getenv("MAX_ANALYTICS_INVESTIGATIONS", "3")), 3))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
