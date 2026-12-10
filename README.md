# Store Assistant

[![tests](https://github.com/VyshnaviMoparthi/grocery-store-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/VyshnaviMoparthi/grocery-store-agent/actions/workflows/tests.yml)

An AI assistant for grocery store managers. Ask in plain English, for example
*"Why is my milk delivery late?"* or *"What runs out before Friday?"*, and get a short,
friendly answer built only from live store data and company policies.

The interesting part is not the chat. It is the guardrails around it: the model can only
see what the logged-in user is allowed to see, every number in an answer is checked
against the data, and every step is traced.

```text
Q: Why is my milk delivery late?
A: Your dairy delivery from FreshFarm is running about 12 hours late because the truck
   broke down near the depot. A replacement truck should arrive around 7:50 pm. You only
   have about a day of whole milk left, so keep fridge space clear for it.
   (updated 2 min ago)
```

## What it does

| Tool | Answers questions like | Data |
| --- | --- | --- |
| `get_stock_forecast` | "What runs out this week?", "How many oat milks are left?" | Inventory + a pre-computed forecast |
| `get_delivery_status` | "Is my produce delivery late? Why?" | Deliveries with ETA and delay reason |
| `search_policies` | "How do I handle damaged supplier goods?" | Versioned policy documents (RAG) |

## Architecture

```mermaid
flowchart LR
    U[Store or regional manager] --> UI[Streamlit chat]
    UI --> A[Agent loop<br/>Gemini function calling]
    A -->|tool call + logged-in user| T[Tools]
    T --> DB[(DuckDB<br/>inventory · sales · deliveries)]
    T --> V[(ChromaDB<br/>policy chunks)]
    FJ[Forecast job] --> DB
    SYNC[Policy sync] --> V
    A --> G{Grounding check}
    G -- numbers not in data --> R[Ask model to rewrite once]
    R --> G
    G --> P[Name scrubber] --> UI
    A -.-> LF[Langfuse<br/>traces · prompts · scores]
```

**Agent loop** (`assistant/agent.py`): send the question and tool list to Gemini, run any
tool it asks for, return the result, repeat (max 5 steps), then verify and clean the
final answer. Only `_call_llm` touches the model, so switching to a private model in the
company cloud changes one function.

## Safety model

These are tested in `tests/test_security.py` and run in CI on every push.

- **Identity comes from the login, never from the model.** `run_tool` injects the user.
  Any `user` or unknown argument the model tries to pass is dropped before the tool runs.
- **Row-level access.** A store manager sees only their own store; a regional manager
  sees only stores in their region. One function, `_allowed_stores`, makes that decision.
- **Column-level access.** Cost and margin are never even `SELECT`ed for store managers.
- **No employee names.** Name columns are never queried, and a second layer scrubs any
  known name from free text (delay notes, policies) and from the final answer.
- **Policy versions.** Only the newest version of each policy is indexed. When a new
  version arrives, the old chunks are deleted first. Regional-only policies are filtered
  by audience. Search is hybrid (vectors + BM25), so exact codes like `POL-004` or
  `DG-3` are found too.
- **Grounding check** (`assistant/grounding.py`). Every number in the answer must match
  tool data, allowing sensible rounding, minutes shown as hours, times and prices. If a
  number was invented, the model gets one chance to rewrite; the result is scored in
  Langfuse either way.
- **Prompt-injection hygiene.** The system prompt tells the model that tool results are
  data, not instructions. Tools return small JSON, never raw tables.

## Performance by design

The assistant never scans the large `sales` table at question time. An hourly
**forecast job** (`data/forecast_job.py`) learns weekday vs weekend sales rates from the
last 4 weeks and writes a small `forecast_summary` table that the stock tool reads.

## Observability

Everything is traced in **Langfuse**: each LLM step, each tool call, the grounding check
and a `grounded` score per answer. The **system prompt is managed in Langfuse** with a
label (`production` / `staging`), so a new prompt can be tested and rolled out without a
deploy. A local copy is used as a fallback if Langfuse is unreachable.

## Tests

| Suite | What it checks | Needs an API key |
| --- | --- | --- |
| `test_security.py` | Access control, hidden columns, no names, policy versions, hybrid search | Embeddings only |
| `test_grounding.py` | The number checker on good and bad answers | No |
| `test_agent_eval.py` | End-to-end questions against real Gemini, plus the repair path | Yes |

CI runs security and grounding tests on every push. The agent evaluation runs on `main`
or on demand, to save API quota.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # add your GEMINI_API_KEY
python data/generate_data.py       # creates seeded demo data + policies
streamlit run app.py
```

Pick a demo user (store manager or regional manager) in the sidebar and start asking.
`python scripts/try_tools.py` exercises the tools directly, without the LLM.

Optional: add `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` to `.env`
for tracing. To deploy on Streamlit Cloud, copy `.streamlit/secrets.toml.example` into
the app's secrets and set `APP_PASSWORD` so a public URL can't spend your quota.

## Project layout

```
app.py                    Streamlit chat UI (password gate, user picker, "how I got this" panel)
assistant/
  agent.py                agent loop, prompt loading, grounding repair, tracing
  tools.py                the three tools + row/column access control
  auth.py                 User model (from the login token in production)
  grounding.py            number-level hallucination check
  policy_index.py         policy ingestion (versioned) and hybrid search
  privacy.py              employee-name scrubbing
  tracing.py              Langfuse client
data/
  generate_data.py        seeded demo data
  forecast_job.py         hourly forecast summary
  policies/               sample policy documents with version + audience metadata
tests/                    security, grounding and agent evaluation tests
```

## Production notes

The demo stands in for real systems: DuckDB for the data warehouse, a user picker for
Entra ID sign-in, local Markdown for SharePoint policies (synced hourly via Microsoft
Graph delta in production), and a regex scrubber where Microsoft Presidio would be used.
Each one sits behind a small function so it can be swapped without touching the agent.

All data in this repo is generated and fictional.
