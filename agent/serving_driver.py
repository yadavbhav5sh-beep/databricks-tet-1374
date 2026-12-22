"""Model-from-code serving driver for the Travel & Hospitality Intelligence
Assistant (Task 11 serving, Task 12 end-to-end).

This file is logged with mlflow.pyfunc.log_model(python_model="serving_driver.py",
code_paths=[agent dir]) and deployed to the tet1374_travel_assistant Model
Serving endpoint via databricks.agents.deploy().  It wraps the Task 9 LangGraph
multi-agent assistant (agent.py) behind the Databricks agent input schema:

    {"messages": [{"role": "user", "content": "..."}],
     "params": {"confirmed": bool, "prior_state": {...}}}

and returns the assistant answer together with the run's evidence grouped by
evidence type (internal_data / internal_policy / external_research), the agents
and tools that were used, any errors, the confirmation flag for multi-turn
action requests and the MLflow trace id, so the Task 12 Databricks App can
display a complete, auditable response.

No tokens in code: in Model Serving this file authenticates as the endpoint's
service principal through the environment Databricks provides.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import uuid
from pathlib import Path

import mlflow
from mlflow.models import set_model


def _import_travel_agent():
    """Import the Task 9 agent module (agent.py) reliably in BOTH the
    notebook (logging time) and the serving container. code_paths/ copies the
    agent directory without __init__.py, so a plain `import agent` resolves to
    an empty namespace package in serving - load the file explicitly instead."""
    mod = globals().get("_travel_agent_mod")
    if mod is not None:
        return mod
    here = Path(__file__).resolve().parent
    candidates = [
        here / "agent.py",                     # original repo layout (logging time)
        here / "agent" / "agent.py",           # code dir next to the driver
        here / "code" / "agent.py",            # mlflow artifact: code/ flattened
        here / "code" / "agent" / "agent.py",  # mlflow artifact: code/agent/agent.py
    ]
    for agent_py in candidates:
        if agent_py.is_file():
            spec = importlib.util.spec_from_file_location("travel_agent_impl", agent_py)
            m = importlib.util.module_from_spec(spec)
            sys.modules["travel_agent_impl"] = m
            spec.loader.exec_module(m)
            globals()["_travel_agent_mod"] = m
            return m
    # last resort: bounded search for an agent.py that defines run_request
    for p in sorted(here.rglob("agent.py")):
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        if "def run_request" in text:
            spec = importlib.util.spec_from_file_location("travel_agent_impl", p)
            m = importlib.util.module_from_spec(spec)
            sys.modules["travel_agent_impl"] = m
            spec.loader.exec_module(m)
            globals()["_travel_agent_mod"] = m
            return m
    raise RuntimeError(
        "agent.py not found next to serving_driver.py - check the code_paths "
        "setting of mlflow.pyfunc.log_model"
    )


travel_agent = _import_travel_agent()


# Configuration is read from environment variables supplied by the serving
# endpoint configuration (agents.deploy(environment_vars=...)) - never tokens.
CATALOG = os.environ.get("AGENT_CATALOG", "dev")
EXPERIMENT = os.environ.get("AGENT_EXPERIMENT_NAME", "")


# ---------------------------------------------------------------------------
# Lazy initialisation - happens on the first request inside the serving
# container.  The agent's tools (Unity Catalog functions, read-only gold SQL,
# ai_query LLM calls) run through a serverless Spark session created as the
# endpoint's service principal.
# ---------------------------------------------------------------------------
def _serving_spark():
    from databricks.connect import DatabricksSession
    return DatabricksSession.builder.serverless().getOrCreate()


def _ensure_initialised():
    if travel_agent._graph is None:
        experiment = EXPERIMENT or "/Users/yadavbhav5sh@gmail.com/tet1374_task11_serving"
        travel_agent.init(_serving_spark(), catalog=CATALOG, experiment=experiment)


# ---------------------------------------------------------------------------
# Input handling - accept the agent schema, a bare message list or a string
# ---------------------------------------------------------------------------
_CONFIRM_RE = re.compile(
    r"\b(confirm|confirmed|i confirm|i agree|proceed|go ahead|haan|pakka|bilkul)\b",
    re.I,
)


def _params_dict(params):
    if params is None:
        return {}
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            params = {}
    return params if isinstance(params, dict) else {}


def _extract(model_input, params):
    """Normalise the input to (last_user_text, params dict).

    NOTE: with a ChatAgent signature, mlflow's pyfunc schema enforcement
    converts the request dict {"messages": [...], "custom_inputs": {...}}
    into a ONE-ROW pandas DataFrame with 'messages' and 'custom_inputs'
    columns BEFORE it reaches PythonModel.predict - handle that shape here
    (both in local pyfunc.predict and inside the serving container)."""
    p = _params_dict(params)
    if isinstance(model_input, str):
        return model_input, p
    # one-row DataFrame produced by pyfunc schema enforcement
    if (
        hasattr(model_input, "iloc")
        and hasattr(model_input, "columns")
        and len(model_input) == 1
    ):
        try:
            row = model_input.iloc[0]
            msgs = row.get("messages") if hasattr(row, "get") else None
            ci = row.get("custom_inputs") if hasattr(row, "get") else None
            if isinstance(ci, dict):
                p.update(_params_dict(ci))
            if isinstance(msgs, list) and msgs:
                last = msgs[-1]
                text = last.get("content") if isinstance(last, dict) else str(last)
                return text or "", p
        except Exception:
            pass
    if isinstance(model_input, dict):
        p.update(_params_dict(model_input.get("custom_inputs")))
        p.update(_params_dict(model_input.get("params")))
        msgs = model_input.get("messages")
        if isinstance(msgs, list) and msgs:
            last = msgs[-1]
            text = last.get("content") if isinstance(last, dict) else str(last)
        else:
            text = (
                model_input.get("input")
                or model_input.get("text")
                or model_input.get("query")
                or ""
            )
        return text or "", p
    if isinstance(model_input, list) and model_input:
        last = model_input[-1]
        text = last.get("content") if isinstance(last, dict) else str(last)
        return text or "", p
    return str(model_input), p


# Evidence types produced by the agent, with display labels for the app.
EVIDENCE_LABELS = {
    "internal_data": "Booking & payment facts (TravelCo Gold data)",
    "internal_policy": "Internal policy documents (RAG store)",
    "external_research": "External research (public web)",
}


# Context keys carried across turns so a confirmation message completes
# the pending action in turn 2.  Routing state (intents, plan, results) is
# deliberately NOT carried: detect() re-runs for every request, otherwise the
# assistant replays the previous turn's answer verbatim.
_PRIOR_STATE_KEYS = ("customer_id", "booking_id", "pending_action")


def _assistant_messages(text):
    """ChatAgent-schema message list - every message needs a unique id
    (the serving/agent framework validates messages[0].id)."""
    return [{"id": str(uuid.uuid4()), "role": "assistant", "content": text or ""}]


class TravelAssistantModel(mlflow.pyfunc.PythonModel):
    """Serves the Task 9 LangGraph multi-agent assistant (agent.py)."""

    def predict(self, context, model_input, params=None):
        text, p = _extract(model_input, params)
        if not text or not str(text).strip():
            return {
                "messages": _assistant_messages("Please type a question."),
                "finish_reason": "stop",
                "custom_outputs": {
                    "answer": "Please type a question.",
                    "evidence": {},
                    "evidence_labels": EVIDENCE_LABELS,
                    "agents_used": [],
                    "tools_used": [],
                    "tool_calls": [],
                    "errors": [],
                    "confirmation_required": False,
                },
            }

        prior = p.get("prior_state") or {}
        confirmed = bool(p.get("confirmed")) or (
            bool(prior.get("pending_action"))
            and bool(_CONFIRM_RE.search(str(text)))
        )

        _ensure_initialised()
        state = travel_agent.run_request(
            text, confirmed=confirmed, prior_state=prior, scenario="serving"
        )

        # sources grouped by evidence type
        evidence = {}
        for e in state.get("evidence") or []:
            tag = (e.get("tag") or "other") if isinstance(e, dict) else "other"
            evidence.setdefault(tag, []).append({
                "source": e.get("source", ""),
                "content": e.get("content", ""),
            })

        tool_calls = state.get("tool_calls") or []
        agents_used = sorted({tc.get("agent") for tc in tool_calls if tc.get("agent")})
        tools_used = sorted({tc.get("tool") for tc in tool_calls if tc.get("tool")})

        answer = state.get("final_answer") or ""
        next_state = {k: state[k] for k in _PRIOR_STATE_KEYS if k in state}
        # the pending action is offered for exactly one follow-up turn: it is
        # dropped once the action was executed (SIMULATED) or when this turn
        # was not the action request itself
        if not state.get("confirmation_required"):
            next_state.pop("pending_action", None)

        return {
            "messages": _assistant_messages(answer),
            "finish_reason": "stop",
            "custom_outputs": {
                "answer": answer,
                "evidence": evidence,
                "evidence_labels": EVIDENCE_LABELS,
                "agents_used": agents_used,
                "tools_used": tools_used,
                "tool_calls": tool_calls,
                "intents": state.get("intents") or [],
                "plan": state.get("plan") or [],
                "confirmation_required": bool(state.get("confirmation_required")),
                "pending_action": state.get("pending_action"),
                "prior_state": next_state,
                "errors": state.get("errors") or [],
                "trace_id": state.get("trace_id"),
            },
        }

    def predict_stream(self, context, model_input, params=None):
        """ChatAgent streaming support: the LangGraph assistant produces its
        answer in one piece, so stream it as a single content chunk followed
        by a final chunk that carries the finish reason and the run's
        custom outputs (evidence, agents, tools, confirmation flag)."""
        result = self.predict(context, model_input, params)
        out = result.get("custom_outputs") or {}
        msg = (result.get("messages") or [{}])[-1]
        text = msg.get("content") or ""
        sid = str(uuid.uuid4())
        if text:
            yield {
                "delta": {"id": sid, "role": "assistant", "content": text},
            }
        yield {
            "delta": {"id": sid, "role": "assistant", "content": ""},
            "finish_reason": "stop",
            "custom_outputs": out,
        }


set_model(TravelAssistantModel())
