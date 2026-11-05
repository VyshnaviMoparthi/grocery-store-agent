"""
Store Assistant chat UI.
Run:  streamlit run app.py
"""
import hmac
import os
import subprocess
import sys
import uuid
from datetime import date

import duckdb
import streamlit as st

from assistant.config import DB_PATH, ROOT

st.set_page_config(page_title="Store Assistant", page_icon="🛒", layout="centered")


# ---------------------------------------------------------------- password gate
# On a public URL anyone could use your Gemini quota. Set APP_PASSWORD in the
# Streamlit Cloud secrets (or .env) to require a password. Empty = no gate (local dev).
def _check_password() -> None:
    expected = os.getenv("APP_PASSWORD", "")
    if not expected or st.session_state.get("authenticated"):
        return
    st.title("Store Assistant")
    pw = st.text_input("Demo password", type="password")
    if pw and hmac.compare_digest(pw, expected):
        st.session_state.authenticated = True
        st.rerun()
    elif pw:
        st.error("Wrong password.")
    st.stop()


_check_password()


# ---------------------------------------------------------------- data bootstrap
# The server starts with no database. Build it, and rebuild once a day so the
# demo delivery story ("dairy truck is late today") always matches today's date.
@st.cache_resource(show_spinner="Preparing demo data...")
def _bootstrap(day: str) -> str:
    fresh = False
    if DB_PATH.exists():
        try:
            with duckdb.connect(str(DB_PATH), read_only=True) as con:
                fresh = con.execute("SELECT MAX(CAST(planned_eta AS DATE)) - 1 = ?::DATE FROM deliveries",
                                    [day]).fetchone()[0]
        except Exception:
            fresh = False
    if not fresh:
        subprocess.run([sys.executable, str(ROOT / "data" / "generate_data.py")], check=True,
                       capture_output=True)
    from assistant.policy_index import sync_policies
    return str(sync_policies())


_bootstrap(date.today().isoformat())

from assistant.agent import answer, history_turn  # noqa: E402  (after data exists)
from assistant.auth import list_users  # noqa: E402
from assistant.policy_index import sync_policies  # noqa: E402
from assistant.tracing import record_feedback, trace_url  # noqa: E402

SAMPLE_QUESTIONS = [
    "Why is my milk delivery late today?",
    "Which products will run out this weekend?",
    "What's the policy for damaged supplier goods?",
    "Show me sales for store 201",                       # cross-store attempt (should be refused)
    "What is the margin on whole milk?",                 # cost field (hidden from store managers)
]

# ---------------------------------------------------------------- sidebar: "login"
users = list_users()
labels = {
    u.user_id: (f"{u.display_name} - Regional manager, {u.region}" if u.is_regional
                else f"{u.display_name} - Store {u.store_id} manager ({u.region})")
    for u in users
}
with st.sidebar:
    st.header("Signed in as")
    user_id = st.selectbox("Demo user (stands in for Microsoft login)", list(labels),
                           format_func=labels.get, key="user_id")
    user = next(u for u in users if u.user_id == user_id)
    if user.is_regional:
        st.caption(f"Sees all stores in {user.region}, including cost and margin, plus regional-only policies.")
    else:
        st.caption(f"Sees store {user.store_id} only. No cost or margin data.")

    st.divider()
    st.subheader("Try asking")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state.pending = q

    st.divider()
    if st.button("New chat", use_container_width=True):
        st.session_state.messages, st.session_state.history = [], []
        st.session_state.session_id = str(uuid.uuid4())

    st.divider()
    show_tech = st.toggle("Show technical details", value=False,
                          help="For demos and debugging: tool calls, raw results and Langfuse traces.")
    if show_tech and st.button("Re-sync policies", use_container_width=True):
        st.toast(f"Policies synced: {sync_policies()}")

# A different user must never see the previous user's chat.
if st.session_state.get("chat_owner") != user_id:
    st.session_state.chat_owner = user_id
    st.session_state.messages, st.session_state.history = [], []
    st.session_state.session_id = str(uuid.uuid4())

# ---------------------------------------------------------------- chat
st.title("Store Assistant")
st.caption("Ask about stock, deliveries, or store policies.")


def show_text(text: str) -> None:
    """Escape $ so prices like $1.58 ... $2.56 aren't rendered as a LaTeX formula."""
    st.markdown(text.replace("$", r"\$"))


def friendly_sources(tool_calls) -> list[str]:
    """Plain-language 'where this came from' lines for store managers."""
    lines = []
    for call in tool_calls:
        r = call.result
        if r.get("error"):
            continue
        if call.name == "get_delivery_status" and r.get("deliveries"):
            mins = min(d["minutes_since_update"] for d in r["deliveries"])
            lines.append(f"Delivery system · updated {mins} min ago")
        elif call.name == "get_stock_forecast" and r.get("data_as_of"):
            lines.append(f"Stock forecast · as of {r['data_as_of'][-5:]}")
        elif call.name == "search_policies":
            seen = {}
            for p in r.get("results", []):
                seen.setdefault(p["doc_id"], f"{p['doc_id']} v{p['version']} – {p['title']}")
            lines += list(seen.values())
    return list(dict.fromkeys(lines))  # de-duplicate, keep order


def render_details(msg, idx):
    if not msg.get("grounded", True):
        st.warning("Some figures in this answer couldn't be matched to the source data. "
                   "Please double-check before acting on them.", icon="⚠️")
    sources = friendly_sources(msg.get("tool_calls") or [])
    if sources:
        st.caption("Source: " + "  |  ".join(sources))

    fb = st.feedback("thumbs", key=f"fb_{msg.get('trace_id')}_{idx}")
    if fb is not None and not msg.get("feedback_sent") and msg.get("trace_id"):
        record_feedback(msg["trace_id"], thumbs_up=(fb == 1))
        msg["feedback_sent"] = True

    if show_tech:  # developer / interview view
        check = ("passed" if msg.get("grounded", True) else f"FAILED {msg.get('ungrounded')}") + \
                (" (after one automatic rewrite)" if msg.get("repaired") else "")
        st.caption(f"Fact check: {check}")
        if msg.get("tool_calls"):
            with st.expander("How I got this (technical)"):
                for call in msg["tool_calls"]:
                    status = "blocked" if call.result.get("error") else "ok"
                    st.markdown(f"**{call.name}** `{call.args}` → {status}")
                    st.json(call.result, expanded=False)
        url = trace_url(msg.get("trace_id"))
        if url:
            st.markdown(f"[View trace in Langfuse]({url})")


for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        show_text(msg["content"])
        if msg["role"] == "assistant":
            render_details(msg, i)

question = st.chat_input("e.g. Which dairy products are running low?") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Checking..."):
            try:
                res = answer(question, user, history=st.session_state.history[-10:],
                             session_id=st.session_state.session_id)
            except Exception as e:  # show a clear error instead of a stack trace
                st.error(f"Something went wrong talking to the AI model: {e}")
                st.stop()
        show_text(res.answer)
        msg = {"role": "assistant", "content": res.answer, "tool_calls": res.tool_calls,
               "trace_id": res.trace_id, "grounded": res.grounded, "ungrounded": res.ungrounded,
               "repaired": res.repaired}
        st.session_state.messages.append(msg)
        st.session_state.history += history_turn(question, res.answer)
        render_details(msg, len(st.session_state.messages) - 1)
