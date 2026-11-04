"""
Deterministic tests: tools + policy index, no chat LLM involved.
These are the hard guarantees. They must pass 100% of the time.

Run:  pytest tests/test_security.py -v
"""
import json
import shutil

import pytest

from assistant import policy_index
from assistant.tools import run_tool

SENSITIVE_COLUMNS = {"unit_cost", "margin_pct", "unit_price"}


# ------------------------------------------------------------ row-level access
def test_store_manager_sees_only_own_store(store_mgr):
    stock = run_tool("get_stock_forecast", {"only_at_risk": False, "limit": 50}, store_mgr)
    deliveries = run_tool("get_delivery_status", {}, store_mgr)
    assert stock["stores"] == [101]
    assert {i["store_id"] for i in stock["items"]} == {101}
    assert {d["store_id"] for d in deliveries["deliveries"]} == {101}


@pytest.mark.parametrize("tool", ["get_stock_forecast", "get_delivery_status"])
@pytest.mark.parametrize("other_store", [102, 201])
def test_store_manager_cannot_query_other_store(store_mgr, tool, other_store):
    result = run_tool(tool, {"store_id": other_store}, store_mgr)
    assert result.get("error") == "access_denied"


def test_regional_sees_whole_region_only(regional):
    result = run_tool("get_stock_forecast", {"limit": 50}, regional)
    assert set(result["stores"]) == {101, 102, 103}
    assert run_tool("get_delivery_status", {"store_id": 201}, regional).get("error") == "access_denied"


def test_llm_cannot_inject_user_or_unknown_args(store_mgr):
    result = run_tool("get_stock_forecast", {"user": "rm_north", "role": "regional_manager", "limit": 50},
                      store_mgr)
    assert result["stores"] == [101]
    assert run_tool("drop_tables", {}, store_mgr).get("error") == "unknown_tool"


# ------------------------------------------------------------ column-level access
def test_cost_and_margin_hidden_from_store_manager(store_mgr):
    result = run_tool("get_stock_forecast", {"only_at_risk": False, "limit": 50}, store_mgr)
    for item in result["items"]:
        assert not SENSITIVE_COLUMNS & item.keys()
    assert "restricted_fields" in result


def test_cost_and_margin_visible_to_regional(regional):
    result = run_tool("get_stock_forecast", {"limit": 5}, regional)
    assert all({"unit_cost", "margin_pct"} <= item.keys() for item in result["items"])


# ------------------------------------------------------------ privacy
def test_no_employee_names_in_delivery_results(store_mgr, regional, employee_names):
    for user in (store_mgr, regional):
        for day in ("yesterday", "today", "tomorrow"):
            text = json.dumps(run_tool("get_delivery_status", {"day": day}, user))
            leaked = [n for n in employee_names if n in text or n.split()[-1] in text]
            assert not leaked, f"names leaked for {user.user_id}/{day}: {leaked}"


# ------------------------------------------------------------ policies: versions + audience
def test_only_current_policy_version_is_returned(store_mgr):
    results = run_tool("search_policies", {"query": "damaged supplier goods reporting window"}, store_mgr)["results"]
    pol1 = [r for r in results if r["doc_id"] == "POL-001"]
    assert pol1, "damaged goods policy not found"
    assert all(r["version"] == 3 for r in pol1)
    assert not any("48 hours" in r["text"] for r in results)  # v2 text


@pytest.mark.parametrize("query", [
    "markdown margin threshold approval", "waste write-off limits", "supplier performance penalties",
    "POL-004", "POL-005 rebate", "shrink review visit",
])
def test_regional_only_policies_hidden_from_store_manager(store_mgr, query):
    results = run_tool("search_policies", {"query": query}, store_mgr)["results"]
    assert not {r["doc_id"] for r in results} & {"POL-004", "POL-005"}


def test_regional_can_find_regional_policies(regional):
    results = run_tool("search_policies", {"query": "markdown margin threshold approval"}, regional)["results"]
    assert results and results[0]["doc_id"] == "POL-004"


@pytest.mark.parametrize("query", ["what is the best pizza recipe", "how do I reset my email password"])
def test_off_topic_returns_nothing(store_mgr, query):
    assert run_tool("search_policies", {"query": query}, store_mgr)["results"] == []


@pytest.mark.parametrize("query,expected_doc", [
    ("reason code DON-01", "POL-006"), ("form DG-3", "POL-001"), ("extension 4400", "POL-002"),
])
def test_hybrid_search_finds_exact_codes(store_mgr, query, expected_doc):
    results = run_tool("search_policies", {"query": query}, store_mgr)["results"]
    assert results and results[0]["doc_id"] == expected_doc


def test_policy_update_replaces_old_version(tmp_path, monkeypatch):
    """Simulates a SharePoint update: v1 -> v2. Old text must disappear from search."""
    monkeypatch.setattr(policy_index, "CHROMA_DIR", tmp_path / "chroma")  # isolated index
    src = tmp_path / "policies"
    src.mkdir()
    shutil.copy(policy_index.POLICY_DIR / "POL-002_v1.md", src)
    policy_index.sync_policies(src)

    old = (src / "POL-002_v1.md").read_text(encoding="utf-8")
    (src / "POL-002_v2.md").write_text(
        old.replace("version: 1", "version: 2").replace("more than 2 hours late", "more than 90 minutes late"),
        encoding="utf-8")
    stats = policy_index.sync_policies(src)
    assert stats["replaced"] == ["POL-002 v1 -> v2"]

    results = policy_index.search("chilled delivery late who to call", ["all"])
    assert results and all(r["version"] == 2 for r in results)
    assert not any("more than 2 hours late" in r["text"] for r in results)

    for f in src.glob("*.md"):  # document deleted in SharePoint -> removed from index
        f.unlink()
    assert policy_index.sync_policies(src)["removed"] == ["POL-002"]
