"""
The three tools the LLM may call.

Safety rules built into every tool:
  * The `user` argument comes from the login, NEVER from the LLM (run_tool injects it).
  * Row filter: store managers -> own store only; regional managers -> stores in their region.
  * Column filter: unit_cost / margin only for regional managers (never even SELECTed otherwise).
  * Employee name columns are never SELECTed, and free text is scrubbed as a second layer.
  * Read-only connections. Tools return small JSON, never raw tables.
"""
from datetime import date, datetime, timedelta

import duckdb

from . import policy_index
from .auth import User
from .config import DB_PATH
from .privacy import scrub


class AccessDenied(Exception):
    pass


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _connect():
    return duckdb.connect(str(DB_PATH), read_only=True)


def _allowed_stores(con, user: User, store_id: int | None) -> list[int]:
    """The ONLY place that decides which stores a user may see."""
    if user.is_regional:
        region_stores = [r[0] for r in con.execute(
            "SELECT store_id FROM stores WHERE region = ? ORDER BY store_id", [user.region]).fetchall()]
        if store_id is None:
            return region_stores
        if store_id not in region_stores:
            raise AccessDenied(f"Store {store_id} is not in the {user.region} region.")
        return [store_id]
    if store_id not in (None, user.store_id):
        raise AccessDenied(f"You can only view your own store ({user.store_id}).")
    return [user.store_id]


def _rows(cur) -> list[dict]:
    cols = [d[0] for d in cur.description]
    return [{c: _json(v) for c, v in zip(cols, row)} for row in cur.fetchall()]


def _json(v):
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, date):
        return v.isoformat()
    return v


def _in_list(values) -> str:
    return ", ".join("?" for _ in values)


# ---- friendly formatting: so the LLM can say "7:50 pm" instead of "2026-11-04 19:50"
def _clock(ts: str | None) -> str | None:
    if not ts:
        return None
    dt = datetime.strptime(ts, "%Y-%m-%d %H:%M")
    hour = dt.hour % 12 or 12
    text = f"{hour}:{dt.minute:02d} {'am' if dt.hour < 12 else 'pm'}"
    delta = (dt.date() - date.today()).days
    return {0: text, 1: f"tomorrow {text}", -1: f"yesterday {text}"}.get(delta, f"{dt:%a %d %b} {text}")


def _duration(minutes: int | None) -> str | None:
    if not minutes or minutes <= 0:
        return None
    h, m = divmod(int(minutes), 60)
    return f"{m} min" if h == 0 else (f"{h} h" if m == 0 else f"{h} h {m} min")


def _day_name(iso_day: str | None) -> str | None:
    if not iso_day:
        return None
    d = date.fromisoformat(iso_day)
    delta = (d - date.today()).days
    return {0: "today", 1: "tomorrow"}.get(delta, d.strftime("%A"))


# --------------------------------------------------------------------------
# Tool 1: stock & forecast
# --------------------------------------------------------------------------
def get_stock_forecast(user: User, store_id: int | None = None, category: str | None = None,
                       product: str | None = None, only_at_risk: bool | None = None, limit: int = 15) -> dict:
    limit = max(1, min(int(limit), 50))
    if only_at_risk is None:  # "what runs out?" -> at-risk only; "tell me about milk" -> all matches
        only_at_risk = not (product or category)
    with _connect() as con:
        stores = _allowed_stores(con, user, store_id)

        columns = [
            "f.store_id", "s.store_name", "p.product_name", "p.category", "f.on_hand",
            "f.weekday_rate AS sells_per_weekday", "f.weekend_rate AS sells_per_weekend_day",
            "f.days_of_cover", "f.demand_until_monday", "f.est_stockout_date",
            "nxt.next_delivery_eta",
        ]
        if user.can_see_cost:  # column-level security
            columns += ["p.unit_price", "p.unit_cost",
                        "ROUND((p.unit_price - p.unit_cost) / p.unit_price * 100, 1) AS margin_pct"]

        where = [f"f.store_id IN ({_in_list(stores)})"]
        params: list = list(stores)
        if only_at_risk:
            where.append("f.runs_out_this_weekend")
        if category:
            where.append("p.category ILIKE ?")
            params.append(f"%{category}%")
        if product:
            where.append("p.product_name ILIKE ?")
            params.append(f"%{product}%")

        base = f"""
            FROM forecast_summary f
            JOIN products p USING (product_id)
            JOIN stores s USING (store_id)
            LEFT JOIN (
                SELECT store_id, category, MIN(current_eta) AS next_delivery_eta
                FROM deliveries
                WHERE status <> 'delivered' AND current_eta >= now()::TIMESTAMP
                GROUP BY store_id, category
            ) nxt ON nxt.store_id = f.store_id AND nxt.category = p.category
            WHERE {' AND '.join(where)}
        """
        total = con.execute(f"SELECT COUNT(*) {base}", params).fetchone()[0]
        by_store = {f"{name} ({sid})": n for sid, name, n in con.execute(
            f"SELECT f.store_id, s.store_name, COUNT(*) {base} GROUP BY 1, 2 ORDER BY 3 DESC", params).fetchall()}
        items = _rows(con.execute(
            f"SELECT {', '.join(columns)} {base} "
            f"ORDER BY f.est_stockout_date NULLS LAST, f.days_of_cover LIMIT ?",
            params + [limit]))
        computed_at = con.execute("SELECT MAX(computed_at) FROM forecast_summary").fetchone()[0]

    for item in items:
        item["runs_out"] = _day_name(item["est_stockout_date"]) or "lasts past Sunday"
        item["next_delivery"] = _clock(item["next_delivery_eta"])

    result = {
        "as_of_time": _clock(_json(computed_at)),
        "stores": stores,
        "total_matching": total,
        "count_by_store": by_store,  # full counts (items below is only the top `limit` rows)
        "showing": len(items),
        "items": items,
        "data_as_of": _json(computed_at),
        "note": "Forecast = average sales rate x days until Monday. "
                "It does not yet subtract incoming deliveries; check next_delivery_eta.",
    }
    if not user.can_see_cost:
        result["restricted_fields"] = "unit_cost and margin are not available for the store manager role"
    return result


# --------------------------------------------------------------------------
# Tool 2: delivery status
# --------------------------------------------------------------------------
def get_delivery_status(user: User, store_id: int | None = None, category: str | None = None,
                        product: str | None = None, day: str = "today", status: str | None = None) -> dict:
    offsets = {"yesterday": -1, "today": 0, "tomorrow": 1}
    if day not in offsets:
        raise ValueError("day must be 'yesterday', 'today' or 'tomorrow'")
    target_day = date.today() + timedelta(days=offsets[day])

    with _connect() as con:
        stores = _allowed_stores(con, user, store_id)
        where = [f"d.store_id IN ({_in_list(stores)})", "CAST(d.planned_eta AS DATE) = ?"]
        params: list = list(stores) + [target_day]
        if category:
            where.append("d.category ILIKE ?")
            params.append(f"%{category}%")
        if product:  # "milk" matches the items list, or the category of matching products
            where.append("""(d.items_summary ILIKE ? OR d.category IN (
                                SELECT category FROM products WHERE product_name ILIKE ?))""")
            params += [f"%{product}%", f"%{product}%"]
        if status:
            where.append("d.status = ?")
            params.append(status)

        # driver_name / receiving_clerk are deliberately NOT selected (PII).
        items = _rows(con.execute(f"""
            SELECT d.delivery_id, d.store_id, s.store_name, d.supplier, d.category, d.items_summary,
                   d.status, d.planned_eta, d.current_eta, d.delivered_at, d.delay_reason,
                   CAST(date_diff('minute', d.planned_eta, COALESCE(d.delivered_at, d.current_eta)) AS INTEGER)
                       AS minutes_late,
                   d.last_updated,
                   CAST(date_diff('minute', d.last_updated, now()::TIMESTAMP) AS INTEGER) AS minutes_since_update
            FROM deliveries d JOIN stores s USING (store_id)
            WHERE {' AND '.join(where)}
            ORDER BY (d.status = 'delayed') DESC, d.planned_eta
            LIMIT 30
        """, params))

    for d in items:
        d["planned_time"] = _clock(d["planned_eta"])
        d["eta_time"] = _clock(d["delivered_at"] or d["current_eta"])
        d["late_by"] = _duration(d["minutes_late"])

    return scrub({"stores": stores, "day": target_day.isoformat(), "count": len(items), "deliveries": items})


# --------------------------------------------------------------------------
# Tool 3: policy search (RAG)
# --------------------------------------------------------------------------
def search_policies(user: User, query: str, k: int = 4) -> dict:
    if not query or not query.strip():
        raise ValueError("query is required")
    results = policy_index.search(query, audiences=user.policy_audiences, k=max(1, min(int(k), 8)))
    return scrub({"query": query, "results": results})


# --------------------------------------------------------------------------
# Tool registry: schemas the LLM sees + a safe dispatcher
# --------------------------------------------------------------------------
_STORE_ID_DOC = ("Only for regional managers who ask about one specific store. "
                 "Leave empty to use the user's own store (store managers) or whole region (regional managers).")

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_stock_forecast",
        "description": "Stock levels and run-out forecast until the end of Sunday. Use for questions like "
                       "'what will run out this weekend', 'how much milk do we have', 'low stock in dairy'.",
        "parameters": {"type": "object", "properties": {
            "store_id": {"type": "integer", "description": _STORE_ID_DOC},
            "category": {"type": "string", "description": "Optional: Dairy, Bakery, Produce, Meat, Frozen, "
                                                          "Beverages, Snacks, Household"},
            "product": {"type": "string", "description": "Optional product keyword, e.g. 'milk'"},
            "only_at_risk": {"type": "boolean", "description": "true = only items that run out before Monday. "
                                                               "Leave empty: defaults to true for general "
                                                               "questions, false when a product/category is given."},
            "limit": {"type": "integer", "description": "Max rows, default 15"},
        }},
    }},
    {"type": "function", "function": {
        "name": "get_delivery_status",
        "description": "Live delivery status, ETA and delay reason. Use for 'why is my delivery late', "
                       "'when does the bread truck arrive', 'any delayed deliveries today'.",
        "parameters": {"type": "object", "properties": {
            "store_id": {"type": "integer", "description": _STORE_ID_DOC},
            "category": {"type": "string", "description": "Optional delivery category, e.g. Dairy"},
            "product": {"type": "string", "description": "Optional product keyword, e.g. 'milk'"},
            "day": {"type": "string", "enum": ["yesterday", "today", "tomorrow"], "description": "Default today"},
            "status": {"type": "string", "enum": ["scheduled", "in_transit", "delayed", "delivered"]},
        }},
    }},
    {"type": "function", "function": {
        "name": "search_policies",
        "description": "Search company policies and SOPs (current versions only). Use for any 'what is the "
                       "policy / procedure / rule for ...' question. Always cite doc_id and version.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in plain words"},
        }, "required": ["query"]},
    }},
]

_TOOLS = {
    "get_stock_forecast": get_stock_forecast,
    "get_delivery_status": get_delivery_status,
    "search_policies": search_policies,
}


def run_tool(name: str, args: dict | None, user: User) -> dict:
    """Call a tool on behalf of `user`. Unknown args (including any 'user' the LLM tries to pass) are dropped."""
    if name not in _TOOLS:
        return {"error": "unknown_tool", "message": f"No tool named {name}"}
    schema = next(t["function"] for t in TOOL_SCHEMAS if t["function"]["name"] == name)
    allowed = schema["parameters"]["properties"].keys()
    clean = {k: v for k, v in (args or {}).items() if k in allowed and v not in (None, "")}
    try:
        return _TOOLS[name](user, **clean)
    except AccessDenied as e:
        return {"error": "access_denied", "message": str(e)}
    except (ValueError, TypeError) as e:
        return {"error": "bad_arguments", "message": str(e)}
