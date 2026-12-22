"""Travel & Hospitality Intelligence Assistant - Databricks App (Task 12).

A chat interface for the TravelCo multi-agent assistant served on the
`tet1374_travel_assistant` Model Serving endpoint. Travel operations and
customer-service teams can ask questions and receive a combined response
without using notebooks or endpoints directly.

- The endpoint name is read from the app configuration (app.yaml -> ENDPOINT_NAME).
- The endpoint is called with the APP's service principal - no tokens in code.
- Every response shows: the answer, its sources grouped by evidence type,
  the agents and tools used, and clear status / error messages.
"""
import os
import re

import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config
from databricks.sdk.errors.platform import BadRequest, NotFound, PermissionDenied, TooManyRequests

st.set_page_config(page_title="Travel & Hospitality Intelligence Assistant", page_icon="\u2708\ufe0f", layout="wide")

# ---------------------------------------------------------------------------
# Configuration - the endpoint name comes from app.yaml, never from code
# ---------------------------------------------------------------------------
ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "")
EVIDENCE_ORDER = ["internal_data", "internal_policy", "external_research"]
EVIDENCE_LABELS = {
    "internal_data": "\U0001f4c8 Booking & payment facts (TravelCo Gold data)",
    "internal_policy": "\U0001f4da Internal policy documents (RAG store)",
    "external_research": "\U0001f310 External research (public web)",
    "other": "\U0001f5c2\ufe0f Other sources",
}


@st.cache_resource
def workspace_client() -> WorkspaceClient:
    """Authenticates as the app's service principal (credentials are injected
    by the Databricks Apps runtime - nothing is stored in this file). The
    timeouts are long because the multi-agent answer can take several minutes
    (http_timeout_seconds / retry_timeout_seconds are the effective fields;
    the legacy 'timeout' kwarg is ignored by the SDK)."""
    return WorkspaceClient(config=Config(
        http_timeout_seconds=900, retry_timeout_seconds=900))


def endpoint_url() -> str:
    # Agent-framework serving endpoints are queried at this route
    return f"/serving-endpoints/{ENDPOINT_NAME}/invocations"


# ---------------------------------------------------------------------------
# Endpoint call + clear error handling
# ---------------------------------------------------------------------------
def ask_endpoint(messages, custom_inputs):
    """Send one request to the served assistant. Returns (response, error):
    exactly one of the two is not None."""
    if not ENDPOINT_NAME:
        return None, "The app configuration (app.yaml) does not define ENDPOINT_NAME."
    body = {"messages": messages, "custom_inputs": custom_inputs}
    try:
        resp = workspace_client().api_client.do("POST", endpoint_url(), body=body)
        return resp, None
    except NotFound:
        return None, (
            f"\u274c Endpoint not available: the serving endpoint `{ENDPOINT_NAME}` does not "
            "exist or is not deployed. Deploy it (Task 11) and try again."
        )
    except PermissionDenied:
        return None, (
            f"\u274c Permission denied: this app's service principal does not have "
            f"CAN_QUERY on the endpoint `{ENDPOINT_NAME}`. Grant it and try again."
        )
    except TooManyRequests:
        return None, (
            "\u26a0\ufe0f The endpoint is rate-limited or at capacity right now. "
            "Please wait a few seconds and ask again."
        )
    except BadRequest as e:
        text = f"{e}"
        if re.search(r"scaling|warming|not ready|cold start", text, re.I):
            return None, (
                "\u26a0\ufe0f The endpoint is starting up after inactivity (scale-to-zero). "
                "Please try again in about a minute."
            )
        return None, (
            "\u274c The endpoint rejected the request or the model failed while "
            f"processing it (a tool may be unavailable): {text[:400]}"
        )
    except TimeoutError:
        return None, (
            "\u26a0\ufe0f The endpoint timed out - it may be scaling up from zero after "
            "inactivity. Please try again in about a minute."
        )
    except Exception as e:  # connection/timeout errors, bad status lines
        text = f"{type(e).__name__}: {e}"
        if re.search(r"timed?\s?out|timeout|ReadTimeout|ConnectTimeout", text, re.I):
            return None, (
                "\u26a0\ufe0f The endpoint timed out - it may be scaling up from zero "
                "after inactivity. Please try again in about a minute."
            )
        if re.search(r"PROVISIONING|DEPLOYMENT_IN_PROGRESS|not ready", text, re.I):
            return None, (
                "\u23f3 The endpoint is still deploying / provisioning. Please try again "
                "in a few minutes."
            )
        return None, f"\u274c Unexpected error while calling the endpoint: {text}"


def _custom_outputs(resp) -> dict:
    """Extract the structured run details from the agent response."""
    if isinstance(resp, dict):
        out = resp.get("custom_outputs") or {}
        if isinstance(out, str):
            try:
                out = {} if not out.strip() else None
            except Exception:
                out = {}
        if not isinstance(out, dict):
            out = {}
        if not out and isinstance(resp.get("messages"), list) and resp["messages"]:
            # endpoints that strip custom_outputs still return the message text
            last = resp["messages"][-1] or {}
            out = {"answer": last.get("content", "")}
        return out
    return {"answer": str(resp)}


# ---------------------------------------------------------------------------
# Response rendering
# ---------------------------------------------------------------------------
def render_evidence(out):
    evidence = out.get("evidence") or {}
    labels = out.get("evidence_labels") or {}
    if not evidence:
        st.caption("(no sources were used for this answer)")
        return
    ordered = [t for t in EVIDENCE_ORDER if t in evidence] + [
        t for t in evidence if t not in EVIDENCE_ORDER
    ]
    for tag in ordered:
        items = evidence.get(tag) or []
        label = labels.get(tag) or EVIDENCE_LABELS.get(tag, tag)
        with st.expander(f"{label} - {len(items)} source(s)"):
            for i, item in enumerate(items, 1):
                st.markdown(f"**Source {i}:** `{item.get('source', '(unknown)')}`")
                content = (item.get("content") or "").strip()
                if content:
                    st.caption(content[:700] + ("..." if len(content) > 700 else ""))


def render_agents_tools(out):
    agents = out.get("agents_used") or []
    tools = out.get("tools_used") or []
    tool_calls = out.get("tool_calls") or []
    st.markdown(
        "**Agents used:** "
        + (", ".join(a for a in agents) if agents else "(none)")
        + "\n\n**Tools used:** "
        + (", ".join(f"`{t}`" for t in tools) if tools else "(none)")
    )
    if tool_calls:
        with st.expander(f"Tool call details ({len(tool_calls)} calls)"):
            rows = [
                {
                    "agent": tc.get("agent", ""),
                    "tool": tc.get("tool", ""),
                    "ok": "\u2705" if tc.get("ok") else "\u274c failed",
                    "args": str(tc.get("args", ""))[:200],
                }
                for tc in tool_calls
                if isinstance(tc, dict)
            ]
            st.table(rows)


def render_status(out):
    errors = out.get("errors") or []
    trace_id = out.get("trace_id")
    if errors:
        for e in errors:
            st.error(f"A tool/agent reported a problem: {str(e)[:500]}")
    else:
        st.success("\u2705 Response completed - all agents and tools finished successfully.")
    if out.get("confirmation_required"):
        st.warning(
            "\u270b An action (cancellation / refund / change) is pending. TravelCo "
            "never executes actions automatically - reply with an explicit "
            "confirmation such as \"I confirm the cancellation of booking 401\" if "
            "you want to proceed. Only a SIMULATED request is recorded."
        )
    if trace_id:
        st.caption(f"MLflow trace id: `{trace_id}`")


# ---------------------------------------------------------------------------
# Chat UI
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []       # list of dicts for re-render
if "prior_state" not in st.session_state:
    st.session_state.prior_state = {}   # multi-turn context from the last run
if "pending_action" not in st.session_state:
    st.session_state.pending_action = None

st.title("\u2708\ufe0f Travel & Hospitality Intelligence Assistant")
st.caption(
    "Travel operations & customer service chat - answers come from the deployed "
    "multi-agent assistant (booking facts from Gold, internal policy documents, "
    "external research)."
)

with st.sidebar:
    st.header("Connection")
    if ENDPOINT_NAME:
        st.markdown(f"**Serving endpoint**\n\n`{ENDPOINT_NAME}`  \n(set in app.yaml - the app configuration)")
    else:
        st.error("ENDPOINT_NAME is not configured in app.yaml")
    st.markdown("**Authentication**\n\nThis app calls the endpoint with its own "
                "service principal - no tokens are stored in the code.")
    st.divider()
    st.markdown(
        "**What each answer shows**\n\n- the answer\n- sources grouped by evidence "
        "type (Gold data / internal policy / external research)\n- agents and tools "
        "used\n- status and error messages"
    )

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            st.markdown(msg.get("answer", ""))
            out = msg.get("out", {})
            render_evidence(out)
            render_agents_tools(out)
            render_status(out)
        else:
            st.markdown(msg["text"])

question = st.chat_input("Ask a question - policy, booking, destinations, or the Final Business Challenge")

if question:
    st.session_state.history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        messages = [{"role": "user", "content": question}]
        custom_inputs = {
            "confirmed": False,
            "prior_state": st.session_state.prior_state,
        }
        with st.spinner(
            "The multi-agent assistant is working (booking facts, policy retrieval, "
            "research and synthesis) - this can take a minute..."
        ):
            resp, error = ask_endpoint(messages, custom_inputs)

        if error:
            st.session_state.prior_state = {}
            st.session_state.pending_action = None
            st.error(error)
            st.session_state.history.append(
                {"role": "assistant", "answer": f"*(no answer - {error})*", "out": {}}
            )
        else:
            out = _custom_outputs(resp)
            answer = out.get("answer", "")
            if not answer and isinstance(resp, dict):
                msgs = resp.get("messages") or []
                if msgs and isinstance(msgs[-1], dict):
                    answer = msgs[-1].get("content", "")
            st.session_state.prior_state = out.get("prior_state") or {}
            st.session_state.pending_action = out.get("pending_action")
            st.markdown(answer or "*(empty response)*")
            render_evidence(out)
            render_agents_tools(out)
            render_status(out)
            st.session_state.history.append(
                {"role": "assistant", "answer": answer, "out": out}
            )
