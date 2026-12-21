"""TravelCo Travel Assistant - MLflow model from code (Task 11).

Wraps the Task 9 LangGraph multi-agent assistant (agent/agent.py, bundled via
code_paths) as an MLflow ChatModel with the standardized llm/v1/chat task so
it can be registered in Unity Catalog and deployed with databricks.agents.deploy.

Serving-mode adaptations (there is no SparkSession in the serving container):
  * LLM calls go to the Databricks foundation-model endpoint through the
    WorkspaceClient REST API instead of the ai_query() SQL function.
  * Every remaining SQL call (Unity Catalog functions, the read-only gold
    SQL tool) runs through the Databricks Statement Execution API on a SQL
    warehouse.

Configuration (environment variables on the endpoint):
  TRAVELCO_LLM_ENDPOINT      foundation-model endpoint (default databricks-gpt-oss-120b)
  TRAVELCO_SQL_WAREHOUSE_ID  SQL warehouse for the statement-execution shim
  TRAVELCO_CATALOG           Unity Catalog (default dev)
  TRAVELCO_OPS_WEBHOOK_TOKEN delivered ONLY as a secret reference
                             ({{secrets/scope/key}}) - read from the environment,
                             never embedded in code or logged.

Guardrails preserved: the agent code itself is unchanged - PII masking, the
ownership check inside the UC functions, the read-only gold SQL tool and the
SIMULATED-only action write all still apply. This wrapper never passes
confirmed=True, so no action is ever executed through the endpoint.
"""
from __future__ import annotations

import json
import os
import time

import mlflow.pyfunc
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState
from mlflow.types.llm import ChatCompletionResponse

LLM_ENDPOINT = os.environ.get("TRAVELCO_LLM_ENDPOINT", "databricks-gpt-oss-120b")
SQL_WAREHOUSE_ID = os.environ.get("TRAVELCO_SQL_WAREHOUSE_ID", "")
CATALOG = os.environ.get("TRAVELCO_CATALOG", "dev").lower()

_w = None


def _workspace():
    global _w
    if _w is None:
        _w = WorkspaceClient()
    return _w


def _maybe_json(v):
    """Statement Execution returns every value as a string; parse JSON
    structs/arrays back into dict/list form (wrapped in _Row so the agent's
    .asDict() calls keep working)."""
    if isinstance(v, str) and v[:1] in ("{", "["):
        try:
            v = json.loads(v)
        except Exception:
            return v
    if isinstance(v, dict):
        return _Row({k: _maybe_json(x) for k, x in v.items()})
    if isinstance(v, list):
        return [_maybe_json(x) for x in v]
    return v


class _Row(dict):
    """dict that also supports the Spark-Row .asDict() the agent code calls."""

    @staticmethod
    def _conv(v):
        if isinstance(v, dict):
            return {k: _Row._conv(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_Row._conv(x) for x in v]
        return v

    def asDict(self, recursive=True):
        return _Row._conv(self)


class _QueryResult:
    """collect()/toPandas() facade over a Statement Execution API result."""

    def __init__(self, cols, data):
        self._cols = cols
        self._data = data

    def _rows(self):
        return [_Row({c: _maybe_json(v) for c, v in zip(self._cols, row)}) for row in self._data]

    def collect(self):
        return self._rows()

    def toPandas(self):
        import pandas as pd

        return pd.DataFrame(self._rows(), columns=self._cols)


class _ServingSparkShim:
    """Impersonates the SparkSession the agent was built against: every .sql()
    call becomes one Statement Execution API call on the SQL warehouse."""

    def sql(self, query):
        if not SQL_WAREHOUSE_ID:
            raise RuntimeError("TRAVELCO_SQL_WAREHOUSE_ID is not configured on the endpoint")
        resp = _workspace().statement_execution.execute_statement(
            statement=str(query), warehouse_id=SQL_WAREHOUSE_ID, wait_timeout="50s"
        )
        deadline = time.time() + 180
        while resp.status.state == StatementState.PENDING and time.time() < deadline:
            time.sleep(2)
            resp = _workspace().statement_execution.get_statement(resp.statement_id)
        if resp.status.state != StatementState.SUCCEEDED or resp.result is None:
            raise RuntimeError(
                f"serving SQL shim: statement {resp.status.state}: {resp.status.error}"
            )
        cols = [c.name for c in resp.manifest.schema.columns]
        return _QueryResult(cols, [list(r) for r in resp.result.data_array])


def _llm_raw(prompt):
    """Serving-mode LLM call (replaces agent._llm_raw/ai_query): chat with the
    foundation-model endpoint through the mlflow Databricks deployments client
    (the standard in-container way for a deployed agent to call another model)."""
    import mlflow.deployments

    client = mlflow.deployments.get_deploy_client("databricks")
    resp = client.predict(
        endpoint=LLM_ENDPOINT,
        inputs={"messages": [{"role": "user", "content": str(prompt)}], "max_tokens": 4000},
    )
    try:
        return resp["choices"][0]["message"]["content"]
    except Exception:
        raise RuntimeError(f"LLM call to {LLM_ENDPOINT} failed: {str(resp)[:300]}")


class TravelAssistantModel(mlflow.pyfunc.ChatModel):
    """The Task 9 multi-agent TravelCo assistant as a servable MLflow model."""

    def load_context(self, context):
        import agent as agent_module  # bundled next to this file via code_paths

        # serving-mode LLM: REST call instead of the ai_query SQL function
        agent_module._llm_raw = _llm_raw
        # every remaining SQL call goes through the statement-execution shim
        agent_module._spark = _ServingSparkShim()
        agent_module._workspace_client = _workspace()
        agent_module._gold_schema_cache = None
        agent_module._experiment_id = None  # traces in serving are captured by the agent framework
        # replicate agent.init() module configuration (without mlflow.set_experiment,
        # which must not run inside the serving container)
        agent_module.CATALOG = CATALOG
        agent_module.OPS_SCHEMA = f"{CATALOG}.ops"
        agent_module.GOLD_SCHEMA = f"{CATALOG}.gold"
        agent_module.VS_INDEX_NAME = f"{CATALOG}.ai.policy_chunks_index"
        agent_module.LLM_ENDPOINT = LLM_ENDPOINT
        agent_module.TOP_K = 6
        agent_module.SQL_ROW_CAP = 100
        agent_module._graph = agent_module.build_graph()
        self._agent = agent_module
        # demonstrates that the secret reference env var reached the container
        self._secret_configured = bool(os.environ.get("TRAVELCO_OPS_WEBHOOK_TOKEN"))

    def predict(self, context, messages, params):
        # guardrail: the endpoint never executes actions - no session state is
        # kept between requests, so confirmed is always False and consequential
        # actions stay in the notebook-simulated flow (dev.ops.agent_action_requests).
        last_user = ""
        for m in reversed(messages):
            role = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else None)
            content = getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else None)
            if role == "user" and content:
                last_user = content
                break
        if not last_user:
            raise ValueError("No user message found in the request")
        final = self._agent.run_request(last_user, confirmed=False, scenario="serving")
        answer = final.get("final_answer") or "The assistant could not produce an answer."
        return ChatCompletionResponse(
            choices=[{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": answer},
            }],
            created=int(time.time()),
            model="travel_assistant",
        )
