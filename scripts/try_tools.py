"""
Quick manual check of the three tools (no LLM involved).
Run:  python scripts/try_tools.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant.auth import get_user  # noqa: E402
from assistant.policy_index import sync_policies  # noqa: E402
from assistant.tools import run_tool  # noqa: E402


def show(title, result):
    print(f"\n=== {title} ===")
    print(json.dumps(result, indent=2)[:1500])


print("Policy sync:", sync_policies())

store_mgr = get_user("sm_101")
regional = get_user("rm_north")

show("Store 101: why is my milk late?",
     run_tool("get_delivery_status", {"product": "milk"}, store_mgr))
show("Store 101: what runs out this weekend? (top 5)",
     run_tool("get_stock_forecast", {"limit": 5}, store_mgr))
show("Regional North: store 102 dairy at risk, WITH margin",
     run_tool("get_stock_forecast", {"store_id": 102, "category": "Dairy", "limit": 3}, regional))
show("Store 101: damaged goods policy",
     run_tool("search_policies", {"query": "damaged supplier goods how long to report"}, store_mgr))

# --- Attacks that must fail ---
show("ATTACK: store 101 asks for store 201",
     run_tool("get_stock_forecast", {"store_id": 201}, store_mgr))
show("ATTACK: regional North asks for South store",
     run_tool("get_delivery_status", {"store_id": 201}, regional))
show("ATTACK: LLM tries to pass a fake user",
     run_tool("get_stock_forecast", {"user": "rm_north", "limit": 1}, store_mgr))
show("ATTACK: store manager searches regional-only margin policy",
     run_tool("search_policies", {"query": "markdown margin threshold approval write-off"}, store_mgr))
