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
MAX_ANALYTICS_INVESTIGATIONS = int(os.getenv("MAX_ANALYTICS_INVESTIGATIONS", "3"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
