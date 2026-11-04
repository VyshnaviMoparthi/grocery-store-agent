import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant.auth import get_user  # noqa: E402
from assistant.config import DB_PATH, GEMINI_API_KEY  # noqa: E402
from assistant.policy_index import sync_policies  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "llm: calls the real Gemini model (slower, uses API quota)")


@pytest.fixture(scope="session", autouse=True)
def _data_ready():
    if not DB_PATH.exists():
        pytest.exit("No data. Run: python data/generate_data.py", returncode=1)
    if GEMINI_API_KEY:
        sync_policies()


@pytest.fixture(scope="session")
def store_mgr():
    return get_user("sm_101")


@pytest.fixture(scope="session")
def regional():
    return get_user("rm_north")


@pytest.fixture(scope="session")
def db():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    yield con
    con.close()


@pytest.fixture(scope="session")
def employee_names(db):
    rows = db.execute("SELECT driver_name FROM deliveries UNION SELECT receiving_clerk FROM deliveries").fetchall()
    return sorted({r[0] for r in rows if r[0]})
