"""
Langfuse tracing setup.

Every question becomes one trace:
  store-assistant (agent)
    ├─ llm-step-1 (generation)  model, tokens, latency
    ├─ get_delivery_status (tool)  args + result
    └─ llm-step-2 (generation)  final answer

The `mask` function runs on everything before it is sent to Langfuse,
so employee names are scrubbed from traces too (privacy layer 3).
Production: self-host Langfuse inside the company cloud.
"""
from langfuse import Langfuse, get_client, propagate_attributes  # noqa: F401  (re-exported)

from .privacy import scrub


def _mask(*, data, **_kwargs):
    return scrub(data)


# Creating the client once registers it; get_client() returns this same instance everywhere.
langfuse = Langfuse(mask=_mask)


def trace_url(trace_id: str | None) -> str | None:
    if not trace_id:
        return None
    try:
        return langfuse.get_trace_url(trace_id=trace_id)
    except Exception:
        return None


def record_feedback(trace_id: str, thumbs_up: bool, comment: str | None = None) -> None:
    """Thumbs up/down from the UI becomes a score on the trace (used for monitoring quality)."""
    langfuse.create_score(trace_id=trace_id, name="user_feedback", value=1 if thumbs_up else 0,
                          data_type="BOOLEAN", comment=comment)
