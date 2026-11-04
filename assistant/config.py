import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = ROOT / "data" / "store.duckdb"
POLICY_DIR = ROOT / "data" / "policies"
CHROMA_DIR = ROOT / "data" / "chroma"
POLICY_COLLECTION = "policies"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_AGENT_STEPS = 5  # max LLM <-> tool round trips per question

GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = 768  # gemini-embedding-001 supports 768 / 1536 / 3072; 768 is plenty for ~100k chunks
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.55"))  # below this a chunk is treated as off-topic
