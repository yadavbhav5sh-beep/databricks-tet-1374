"""TravelCo Multi-Agent Assistant -- Task 9: Agentic AI and Multi-Agent Orchestration.

One assistant for requests that need several capabilities: booking/payment lookups
(Analytics Agent), policy explanations (Knowledge Agent - the RAG agent from Task 8)
and external destination research (Research Agent - Wikipedia and web search).
A Supervisor routes every request through a LangGraph StateGraph, and a synthesis
step produces the final answer in labelled sections.

Routing rules (implemented in code, not in an LLM):
    intent            -> agent(s)              -> tools
    ------------------------------------------------------------------
    booking_lookup     -> Analytics             -> Unity Catalog functions
                                                  dev.ops.get_booking_facts,
                                                  dev.ops.get_payment_facts
    aggregate         -> Analytics             -> gold_sql (read-only SELECT,
                                                  restricted to dev.gold)
    policy            -> Knowledge             -> retrieve_policy (Task 8 Vector
                                                  Search index) + LLM
    action (cancel/   -> Analytics + Knowledge -> impact + policy first, then
    refund/change)                                  explicit confirmation, then
                                                  execute_action -> SIMULATED
                                                  request to dev.ops.agent_action_requests
    research          -> Research              -> wikipedia_search / web_search + LLM

Guardrails:
  * Never invent booking facts or policy terms - every fact comes from a tool.
  * Booking details are returned only when the supplied booking ID and customer
    ID belong together (the Unity Catalog functions return NULL otherwise).
  * No tool can change booking or payment data.  The ONLY write in the whole
    workflow is a SIMULATED request row in dev.ops.agent_action_requests, and
    the answer always says the action is simulated.
  * Cancellation/refund/change requests always present the impact first and ask
    for explicit confirmation.
  * Personal data is masked (mask_pii) at every boundary before it is logged,
    traced or stored.
  * MLflow Tracing is enabled: every request, routing decision and tool call is
    recorded as nested spans.
"""
from __future__ import annotations

import datetime
import html
import json
import operator
import os
import re
from typing import Annotated, Optional, TypedDict
from urllib.parse import unquote

import mlflow
import requests
from databricks.sdk import WorkspaceClient
from langgraph.graph import END, START, StateGraph

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CATALOG = "dev"
OPS_SCHEMA = f"{CATALOG}.ops"
GOLD_SCHEMA = f"{CATALOG}.gold"
VS_INDEX_NAME = f"{CATALOG}.ai.policy_chunks_index"   # Task 8 Delta Sync index
LLM_ENDPOINT = "databricks-gpt-oss-120b"                 # Databricks-hosted LLM (as in Task 8)
EXPERIMENT_NAME = "tet1374_task9_multi_agent"
TOP_K = 6                 # passages retrieved per knowledge question
SQL_ROW_CAP = 100          # hard row cap for the read-only gold SQL tool

_spark = None
_workspace_client = None
_graph = None
_experiment_id = None


def _workspace() -> WorkspaceClient:
    global _workspace_client
    if _workspace_client is None:
        _workspace_client = WorkspaceClient()
    return _workspace_client


def init(spark_session, catalog=None, experiment=None):
    """Initialise the agent (call once from the notebook); returns the compiled graph.

    spark_session : the notebook's Spark session (used for the UC functions,
                    the read-only SQL tool and the ai_query LLM calls)
    catalog       : Unity Catalog name (default 'dev')
    experiment    : MLflow experiment name; default '<user home>/tet1374_task9_multi_agent'
    """
    global CATALOG, OPS_SCHEMA, GOLD_SCHEMA, VS_INDEX_NAME
    global _spark, _graph, _experiment_id, _gold_schema_cache
    _gold_schema_cache = None
    _spark = spark_session
    if catalog:
        CATALOG = catalog.lower()
        OPS_SCHEMA = f"{CATALOG}.ops"
        GOLD_SCHEMA = f"{CATALOG}.gold"
        VS_INDEX_NAME = f"{CATALOG}.ai.policy_chunks_index"
    if experiment is None:
        user = _workspace().current_user.me().user_name or "unknown"
        experiment = f"/Users/{user}/{EXPERIMENT_NAME}"
    exp = mlflow.set_experiment(experiment)
    _experiment_id = exp.experiment_id
    _graph = build_graph()
    return _graph


# ---------------------------------------------------------------------------
# PII masking - applied at every boundary before anything is logged/traced/stored
# ---------------------------------------------------------------------------
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_PHONE_RE = re.compile(r"\+?\d[\d\s\-*]{7,}\d")


def mask_pii(text, extra_terms=()):
    """Mask personal data (emails, phones, card numbers, given names) in any text
    that will be logged, traced or stored.  ISO dates are protected."""
    if text is None:
        return text
    s = str(text)
    stashed = []

    def _stash(m):
        stashed.append(m.group(1))
        return f"@@D{len(stashed) - 1}@@"

    s = _DATE_RE.sub(_stash, s)
    s = _CARD_RE.sub("[CARD_NUMBER]", s)
    s = _EMAIL_RE.sub("[EMAIL]", s)
    s = _PHONE_RE.sub("[PHONE]", s)
    for i, d in enumerate(stashed):
        s = s.replace(f"@@D{i}@@", d)
    for term in extra_terms:
        if term and str(term).strip():
            s = s.replace(str(term), "[NAME]")
    return s


# ---------------------------------------------------------------------------
# Graph state (defined in code, per the task)
# ---------------------------------------------------------------------------
def _merge_dict(existing, update):
    out = dict(existing or {})
    out.update(update or {})
    return out


class AgentState(TypedDict, total=False):
    # conversation / request
    messages: Annotated[list, operator.add]      # message log (always PII-masked)
    request: str                                # the (masked) user request
    scenario: str                                # label used in the Task 9 notebook
    confirmed: bool                             # explicit user confirmation given
    # detected intents and routing
    customer_id: Optional[int]
    booking_id: Optional[int]
    intents: list                               # detected intents
    plan: list                                   # ordered agent plan
    next_agent: str                             # current routing decision
    clarification_needed: bool
    pending_action: Optional[str]                # CANCEL_BOOKING / REQUEST_REFUND / CHANGE_BOOKING
    # agent execution
    tool_calls: Annotated[list, operator.add]    # {agent, tool, args, ok}
    results: Annotated[dict, _merge_dict]       # per-agent results
    evidence: Annotated[list, operator.add]      # {tag, source, content}
    errors: Annotated[list, operator.add]       # error strings
    # output
    confirmation_required: bool
    final_answer: str
    trace_id: str


# ---------------------------------------------------------------------------
# Intent detection and planning (routing rules in code)
# ---------------------------------------------------------------------------
def detect(request_text):
    """Rule-based intent detection.  Returns
    (customer_id, booking_id, intents, pending_action, clarification_needed, plan)."""
    text = request_text
    t = text.lower()

    customer_id = None
    booking_id = None
    m = re.search(r"\bcustomer\s*(?:id|no|number)?\s*[:#]?\s*(\d+)", text, re.I)
    if m:
        customer_id = int(m.group(1))
    m = re.search(r"\bbooking\s*(?:id|no|number)?\s*[:#]?\s*(\d+)", text, re.I)
    if m:
        booking_id = int(m.group(1))

    intents = []
    pending_action = None

    # -- consequential action: an imperative cancel/refund/change clause that is
    #    NOT phrased as a question ("cancel booking 398 now" vs "can I cancel ...?")
    action_clause = False
    for clause in re.split(r"[.!?;\n]+", t):
        if re.search(r"\b(cancel|refund|reschedule|change)\b", clause) and not re.search(
            r"\b(can|could|may|might|whether|possible|allowed|allow|does|do|is|are|what|how|tell|right)\b",
            clause,
        ):
            action_clause = True
    # -- an explicitly signalled intention to cancel ("Customer 12 is considering
    #    cancelling booking 401 ... would cancel on 21 December 2026") counts as an
    #    action even though the sentence contains 'is considering', which the
    #    question-word exclusion above would otherwise swallow.
    if re.search(
        r"\b(considering|consider|wants? to|want to|plans? to|plan to|would like to|"
        r"likes? to|would|will|intends? to|intending to|going to)\s+(to\s+)?cancel",
        t,
    ) or re.search(r"\bwould cancel\b", t):
        action_clause = True
    # Hinglish intention/imperative phrasings ("booking 401 cancel karni hai",
    # "meri booking cancel karo", "refund chahiye") count as action requests too.
    if re.search(
        r"\b(cancel|refund|reschedule|change)\w*\s+(karna|karni|karani|karo|kardo|karana|"
        r"karani|dijiye|kijiye|chahiye)",
        t,
    ):
        action_clause = True
    if action_clause:
        intents.append("action")
        if re.search(r"\bcancel", t):
            pending_action = "CANCEL_BOOKING"
        elif re.search(r"\brefund", t):
            pending_action = "REQUEST_REFUND"
        else:
            pending_action = "CHANGE_BOOKING"

    # -- booking / payment lookup
    if booking_id is not None or re.search(r"\bmy booking\b|\bbooking details?\b|\bpayment\b|\bhow much\b|\bstatus\b|\b(meri|apni|hamari|mera|apna)\s+booking\b|\bbooking\s+(dikhao|dikha|dikhaiye|batao|bata|bataiye|chahiye|ki\s+jaankari|ki\s+jankari)", t):
        intents.append("booking_lookup")

    # -- policy / knowledge question
    if re.search(
        r"\b(policy|policies|cancel|cancell|refund|change|charge|fee|notice|check-?in|"
        r"check-?out|free|deposit|faq|allow|allowed|pets?|visa|terms|dates?|"
        r"niyam|niyamon|kanoon|shart|sharton)\b",
        t,
    ):
        intents.append("policy")

    # -- alternative destinations / packages recommendation (internal guidelines +
    #    gold data + current public information, combined in the recommendation)
    if (
        re.search(r"\balternativ\w+", t)
        or re.search(r"\bother (destinations?|packages?|options?|places?)\b", t)
        or re.search(r"\b(koi\s+aur|koi\s+dusra|dusre|doosre|anya)\s+(destination|jagah|package|sthan)", t)
        or (
            re.search(r"\b(suggest|recommend)", t)
            and re.search(r"\b(destinations?|packages?|options?)\b", t)
        )
    ):
        intents.append("alternatives")

    # -- current public information (also required for alternatives
    #    recommendations).  Public-figure / general-knowledge questions ("who is
    #    ms dhoni") and travel-place questions ("best place to travel in jaipur")
    #    also need web research - but never on top of a personal booking request.
    public_figure = re.search(r"\b(who|whom)\s+(is|was|are|were)\b", t) or re.search(
        r"\b(tell\s+me\s+about|information\s+about|biography|wikipedia)\b", t)
    travel_places = re.search(
        r"\b(best|top|good|famous|popular|must[- ]see|attractions?|sights?|"
        r"things?\s+to\s+(do|see|visit)|places?\s+to\s+(visit|see|travel|go|eat)|"
        r"visit|tourism|tourist)\b", t)
    personal_req = ("booking_lookup" in intents or "action" in intents)
    if (
        re.search(
            r"\b(latest|current|recent|news|weather|events?|advisory|outbreak|"
            r"public information|what'?s happening|right now)\b",
            t,
        )
        or "alternatives" in intents
        or (public_figure and not personal_req)
        or (travel_places and not personal_req)
    ):
        intents.append("research")

    # -- aggregate business question / alternative destinations (not personal)
    if (
        re.search(
            r"\b(alternative|other (destinations?|places?|options?)|compare|top \d|top-|best|"
            r"cheapest|most popular|average|revenue|trend|how many|by (destination|hotel|"
            r"supplier|month|quarter|channel|city))\b",
            t,
        )
        and booking_id is None
        and "my booking" not in t
    ):
        intents.append("aggregate")

    # -- graceful fallback: a request that matched NO capability is answered from
    #    the internal document store; a general-knowledge question (who/what/
    #    where/when/why/how, Hinglish kya/kaun/kahan) goes to web research instead.
    if not intents:
        if re.search(
            r"\b(who|what|where|when|why|how|which|whom|tell)\b"
            r"|\b(kya|kaun|kahan|kab|kyun|kaise|batao|bata)\b",
            t,
        ):
            intents.append("research")
        else:
            intents.append("policy")

    # -- a personal booking/action request without BOTH ids cannot be served
    clarification_needed = (
        "booking_lookup" in intents or "action" in intents
    ) and (booking_id is None or customer_id is None)

    # -- plan: analytics first (facts), then knowledge (policy), then research
    plan = []
    if "booking_lookup" in intents or "aggregate" in intents:
        plan.append("analytics")
    if "policy" in intents or "action" in intents:
        plan.append("knowledge")
    if "research" in intents:
        plan.append("research")
    plan = list(dict.fromkeys(plan))

    return customer_id, booking_id, intents, pending_action, clarification_needed, plan


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
def _llm_raw(prompt):
    """Call the Databricks-hosted LLM through the ai_query SQL function (as in Task 8)."""
    if _spark is None:
        raise RuntimeError("agent not initialised - call agent.init(spark) first")
    esc = str(prompt).replace("'", "''")
    return _spark.sql(f"SELECT ai_query('{LLM_ENDPOINT}', '{esc}') AS a").collect()[0]["a"]


@mlflow.trace(name="tool:llm", span_type="TOOL")
def llm(prompt):
    """LLM call (Databricks-hosted model via ai_query). Input is masked first."""
    return _llm_raw(mask_pii(prompt))


@mlflow.trace(name="tool:uc_booking_facts", span_type="TOOL")
def uc_booking_facts(customer_id, booking_id):
    """Booking lookup - ONLY through the Unity Catalog function from Task 10.

    dev.ops.get_booking_facts returns data only when the booking belongs to the
    given customer (ownership guardrail); otherwise it returns NULL and the
    assistant must refuse.  The customer name is masked before the result
    enters any trace or log."""
    if _spark is None:
        raise RuntimeError("agent not initialised - call agent.init(spark) first")
    row = _spark.sql(
        f"SELECT {OPS_SCHEMA}.get_booking_facts({int(booking_id)}, {int(customer_id)}) AS v"
    ).collect()[0]["v"]
    if row is None:
        return None
    d = json.loads(json.dumps(row.asDict(recursive=True), default=str))
    name = d.get("customer_name")
    d["customer_name"] = "[NAME]"
    return json.loads(mask_pii(json.dumps(d, default=str), extra_terms=[name]))


@mlflow.trace(name="tool:uc_payment_facts", span_type="TOOL")
def uc_payment_facts(customer_id, booking_id):
    """Payment lookup - ONLY through the Unity Catalog function from Task 10,
    with the same ownership guardrail.  Read-only."""
    if _spark is None:
        raise RuntimeError("agent not initialised - call agent.init(spark) first")
    row = _spark.sql(
        f"SELECT {OPS_SCHEMA}.get_payment_facts({int(booking_id)}, {int(customer_id)}) AS v"
    ).collect()[0]["v"]
    if row is None:
        return None
    return json.loads(mask_pii(json.dumps(row.asDict(recursive=True), default=str)))


_SQL_FORBIDDEN_RE = re.compile(
    r"\b(insert|update|delete|merge|drop|alter|create|truncate|grant|revoke|set|"
    r"reset|refresh|optimize|vacuum|call|copy|restore|clone|write)\b",
    re.I,
)


@mlflow.trace(name="tool:gold_sql", span_type="TOOL")
def gold_sql(query):
    """Read-only SQL tool restricted to the gold schema.

    Accepts exactly one SELECT/WITH statement; every FROM/JOIN reference must be
    a fully-qualified dev.gold.* object; any data-change keyword is rejected.
    A hard row cap is applied.  Nothing can change booking or payment data here."""
    if _spark is None:
        raise RuntimeError("agent not initialised - call agent.init(spark) first")
    q = re.sub(r"--[^\n]*", "", str(query or "")).strip().rstrip(";").strip()
    if not q or ";" in q:
        raise ValueError("read-only SQL tool: exactly one statement, no semicolons")
    if not re.match(r"(?is)^(select|with)\b", q):
        raise ValueError("read-only SQL tool: only a single SELECT/WITH statement is allowed")
    if _SQL_FORBIDDEN_RE.search(q):
        raise ValueError("read-only SQL tool: data-change statements are not allowed")
    refs = [m.group(2).strip('`"') for m in re.finditer(r"(?i)\b(from|join)\s+`?([\w.]+)`?", q)]
    # CTE names defined in the statement itself are allowed references
    cte_names = {m.group(1).lower() for m in re.finditer(r"(?is)(?:\bwith\b|,)\s*(\w+)\s+as\s*\(", q)}
    if not refs:
        raise ValueError("read-only SQL tool: no table reference found")
    gold_refs = [r for r in refs if r.lower().startswith(GOLD_SCHEMA.lower() + ".")]
    bad = [r for r in refs if not (r.lower().startswith(GOLD_SCHEMA.lower() + ".") or r.lower() in cte_names)]
    if not gold_refs:
        raise ValueError(f"read-only SQL tool: only {GOLD_SCHEMA}.* objects are allowed, found {refs}")
    if bad:
        raise ValueError(f"read-only SQL tool: only {GOLD_SCHEMA}.* objects (or CTEs defined in the statement) are allowed, found {bad}")
    if not re.search(r"(?i)\blimit\b", q):
        q = q + f"\nLIMIT {SQL_ROW_CAP}"
    pdf = _spark.sql(q).toPandas()
    # mask each cell individually - masking the serialized JSON would rewrite
    # long digit sequences (surrogate keys, amounts) to [PHONE]/[CARD] inside
    # the JSON and break the parse
    rows = [
        {k: (mask_pii(str(v)) if isinstance(v, str) else v) for k, v in rec.items()}
        for rec in pdf.to_dict(orient="records")
    ]
    return {"sql": query, "validated_sql": q, "rows": rows, "n_rows": len(rows)}


@mlflow.trace(name="tool:retrieve_policy", span_type="RETRIEVER")
def retrieve_policy(question, k=TOP_K):
    """RAG retrieval on the Task 8 Vector Search index over TravelCo's internal
    documents (ai.policy_chunks).  Returns top-k passages with doc id, section
    and similarity score.

    The span is typed RETRIEVER and each passage additionally carries a
    'page_content' key and a doc_uri in 'metadata', so MLflow GenAI evaluation
    (e.g. the retrieval-groundedness judge) can read the retrieved context
    straight from the trace.  Every other consumer (knowledge agent,
    synthesizer) keeps using the original keys."""
    resp = _workspace().vector_search_indexes.query_index(
        index_name=VS_INDEX_NAME,
        columns=["chunk_id", "doc_id", "title", "section", "page_no", "doc_type", "text"],
        query_text=question,
        num_results=k,
    )
    cols = ["chunk_id", "doc_id", "title", "section", "page_no", "doc_type", "text", "score"]
    passages = [{c: v for c, v in zip(cols, row)} for row in resp.result.data_array]
    for p in passages:
        p["page_content"] = p["text"]
        p["metadata"] = {"doc_uri": f"doc:{p['doc_id']}", "section": p["section"]}
    return passages


@mlflow.trace(name="tool:wikipedia_search", span_type="TOOL")
def wikipedia_search(query, limit=5):
    """Wikipedia search (public information) - used only when current public
    information is needed."""
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": query,
                "format": "json", "srlimit": limit},
        headers={"User-Agent": "TravelCoAgent/1.0"},
        timeout=15,
    )
    r.raise_for_status()
    out = []
    for it in r.json().get("query", {}).get("search", []):
        snippet = html.unescape(re.sub(r"<[^>]+>", "", it.get("snippet", "")))
        out.append({
            "source": "https://en.wikipedia.org/wiki/" + it["title"].replace(" ", "_"),
            "title": it["title"],
            "snippet": snippet,
        })
    return out


DDG_API_ENDPOINT = "https://api.duckduckgo.com/"   # official DuckDuckGo Instant Answer API


def _ddg_api_search(query, limit):
    """Primary backend: DuckDuckGo's official Instant Answer API (keyless,
    format=json). Returns the abstract plus related-topic links with real URLs.
    Every failure path just yields an empty list - the HTML fallback takes over."""
    out = []
    try:
        r = requests.get(
            DDG_API_ENDPOINT,
            params={"q": query, "format": "json", "no_redirect": 1, "no_html": 1,
                    "skip_disambig": 1},
            headers={"User-Agent": "TravelCoAgent/1.0"},
            timeout=15,
        )
        if r.status_code != 200:
            return out
        j = r.json()
        if j.get("AbstractText") and j.get("AbstractURL"):
            out.append({"source": j["AbstractURL"],
                        "title": j.get("Heading") or "DuckDuckGo abstract",
                        "snippet": j["AbstractText"]})

        def _add(url, text):
            clean = html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()
            if url and clean and len(out) < limit:
                out.append({"source": url, "title": clean[:120], "snippet": clean})

        for it in (j.get("Results") or []):
            _add(it.get("FirstURL"), it.get("Text"))
        stack = list(j.get("RelatedTopics") or [])
        while stack and len(out) < limit:
            it = stack.pop(0)
            if not isinstance(it, dict):
                continue
            if it.get("Topics"):
                stack = list(it["Topics"]) + stack
            else:
                _add(it.get("FirstURL"), it.get("Text"))
    except Exception:
        pass
    return out


def _ddg_decode_url(u):
    """DuckDuckGo wraps result links as /l/?uddg=<encoded> - return the real target."""
    m = re.search(r"[?&]uddg=([^&]+)", u or "")
    return unquote(m.group(1)) if m else (u or "")


def _duckduckgo_search(query, limit):
    """Keyless fallback: the DuckDuckGo HTML endpoint, then the lite endpoint.
    Result links are decoded so the answer can cite the REAL source URL."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    def clean(x):
        return html.unescape(re.sub(r"<[^>]+>", "", x or "")).strip()

    out = []
    try:
        r = requests.post("https://html.duckduckgo.com/html/", data={"q": query},
                          headers=headers, timeout=15)
        if r.status_code == 200:
            links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', r.text, re.S)
            snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S)
            for (u, t), s in list(zip(links, snips))[:limit]:
                out.append({"source": _ddg_decode_url(u), "title": clean(t),
                            "snippet": clean(s)})
    except Exception:
        pass
    if not out:
        try:
            r = requests.post("https://lite.duckduckgo.com/lite/", data={"q": query},
                              headers=headers, timeout=15)
            if r.status_code == 200:
                rows = (re.findall(r'href="([^"]+)"[^>]*class="result-link"[^>]*>(.*?)</a>',
                                   r.text, re.S)
                        or re.findall(r'href="([^"]+)"[^>]*rel="nofollow"[^>]*>(.*?)</a>',
                                      r.text, re.S))
                for u, t in rows[:limit]:
                    out.append({"source": _ddg_decode_url(u), "title": clean(t),
                                "snippet": ""})
        except Exception:
            pass
    return out


def _wttr_weather(query):
    """Weather questions additionally get precise CURRENT conditions (temperature,
    humidity, wind, today's forecast) from the free keyless wttr.in JSON API,
    so the answer can carry exact numbers instead of vague climate text."""
    if not re.search(r"(?i)\bweather\b", query or ""):
        return []
    place = re.sub(r"(?i)\b(current|latest|today'?s?|now|the|in|of)\b", " ", query)
    place = re.sub(r"(?i)\bweather\b", " ", place).strip(" ?,.-")
    if not place:
        return []
    try:
        r = requests.get(f"https://wttr.in/{place.replace(' ', '+')}", params={"format": "j1"},
                         headers={"User-Agent": "TravelCoAgent/1.0"}, timeout=15)
        if r.status_code != 200:
            return []
        j = r.json()
        cur = (j.get("current_condition") or [{}])[0]
        fc = (j.get("weather") or [{}])[0]
        hourly = fc.get("hourly") or [{}]
        desc = ((cur.get("weatherDesc") or [{}])[0].get("value")) or ""
        snippet = (
            f"Current weather in {place}: {desc}. "
            f"Temperature {cur.get('temp_C')}C / {cur.get('temp_F')}F, feels like "
            f"{cur.get('FeelsLikeC')}C, humidity {cur.get('humidity')}%, wind "
            f"{cur.get('windspeedKmph')} km/h {cur.get('winddir16Point')}. "
            f"Today's forecast: min {fc.get('mintempC')}C, max {fc.get('maxtempC')}C, "
            f"chance of rain {hourly[len(hourly) // 2].get('chanceofrain')}%."
        )
        return [{"source": f"https://wttr.in/{place.replace(' ', '_')}",
                 "title": f"Current weather conditions for {place} (wttr.in)",
                 "snippet": snippet}]
    except Exception:
        return []


@mlflow.trace(name="tool:web_search", span_type="TOOL")
def web_search(query, limit=5):
    """Current public web information from DuckDuckGo - keyless, no API key
    required. Primary: DuckDuckGo's official Instant Answer API; enriched with
    the DuckDuckGo HTML results (links decoded to the real source URL) so the
    answer can carry a full result list. Weather questions also get precise
    current conditions from wttr.in."""
    out = _ddg_api_search(query, limit)
    if len(out) < limit:
        seen = {o.get("source") for o in out}
        out += [r for r in _duckduckgo_search(query, limit) if r.get("source") not in seen]
    out = _wttr_weather(query) + out
    if not out:
        out.append({"source": "(web search)", "title": "No results returned",
                    "snippet": "The web search returned no usable results."})
    return out


@mlflow.trace(name="tool:request_simulated_action", span_type="TOOL")
def request_simulated_action(customer_id, booking_id, action_type, impact_summary, details):
    """The ONLY write in the whole workflow: a SIMULATED request row in
    dev.ops.agent_action_requests.  No booking or payment data is ever changed -
    a human operations agent executes the real change through the internal
    system.  Everything written here is PII-masked."""
    if _spark is None:
        raise RuntimeError("agent not initialised - call agent.init(spark) first")

    def esc(s):
        return str(s).replace("'", "''")

    _spark.sql(
        f"""INSERT INTO {OPS_SCHEMA}.agent_action_requests
            (created_ts, customer_id, booking_id, action_type, status, impact_summary, details)
            VALUES (current_timestamp(), {int(customer_id)}, {int(booking_id)},
                    '{esc(action_type)}', 'SIMULATED',
                    '{esc(mask_pii(impact_summary))}', '{esc(mask_pii(details))}')"""
    )
    rid = _spark.sql(
        f"""SELECT max(request_id) AS rid FROM {OPS_SCHEMA}.agent_action_requests
            WHERE booking_id={int(booking_id)} AND customer_id={int(customer_id)}
              AND status='SIMULATED'"""
    ).collect()[0]["rid"]
    return {"request_id": rid, "status": "SIMULATED",
            "note": "simulated only - no booking or payment data was changed"}


# ---------------------------------------------------------------------------
# Supervisor node: intent detection, planning and routing
# ---------------------------------------------------------------------------
@mlflow.trace(name="supervisor_routing", span_type="CHAIN")
def supervisor_node(state: AgentState):
    updates = {}
    msgs = []
    if not state.get("intents"):
        customer_id, booking_id, intents, pending_action, needs_clarification, plan = detect(
            state["request"]
        )
        # conversation context: when this turn's text does not mention fresh
        # ids (e.g. an explicit confirmation turn like "I confirm the
        # cancellation"), fall back to the ids already known in this chat -
        # but ONLY for personal booking/action requests; aggregate, policy,
        # alternatives and research questions must not inherit booking ids
        personal = (
            "booking_lookup" in intents or "action" in intents
            or bool(state.get("confirmed"))
        )
        if customer_id is None and personal:
            customer_id = state.get("customer_id")
        if booking_id is None and personal:
            booking_id = state.get("booking_id")
        # keep the pending action being confirmed when the confirm text has
        # no action clause of its own
        if (
            pending_action is None
            and state.get("confirmed")
            and state.get("pending_action")
        ):
            pending_action = state.get("pending_action")
        if needs_clarification and customer_id is not None and booking_id is not None:
            needs_clarification = False
        updates.update({
            "customer_id": customer_id,
            "booking_id": booking_id,
            "intents": intents,
            "plan": plan,
            "pending_action": pending_action,
            "clarification_needed": needs_clarification,
        })
        msgs.append({
            "role": "supervisor",
            "content": mask_pii(
                f"Detected intents: {intents}; plan: {plan}"
                + (f"; action {pending_action} requires explicit confirmation" if pending_action else "")
                + ("; booking ID + customer ID required for booking data" if needs_clarification else "")
            ),
        })

    results = state.get("results") or {}
    # plan: prefer the plan computed in THIS update (state is the pre-update snapshot)
    plan = updates.get("plan", state.get("plan") or [])
    if state.get("confirmed") and state.get("pending_action") and "action" not in results:
        nxt = "execute_action"          # explicit confirmation received -> simulated write
    else:
        remaining = [a for a in plan if a not in results]
        nxt = remaining[0] if remaining else "synthesize"
    updates["next_agent"] = nxt
    msgs.append({"role": "supervisor", "content": f"routing -> {nxt}"})
    updates["messages"] = msgs
    return updates


def _route(state: AgentState):
    return state.get("next_agent") or "synthesize"


# ---------------------------------------------------------------------------
# Analytics Agent
# ---------------------------------------------------------------------------
_SQL_GEN_PROMPT = """You write Databricks SQL. Write ONE single read-only SELECT statement that answers the question.
Rules: use ONLY the tables and views listed in the SCHEMA below, fully qualified as {gold}.<name>; no other schema, table or function may be referenced; no semicolons; no comments.
For time-based reporting use the single as-of date row in {gold}.kpi_as_of_date - never use current_date().
Return ONLY the SQL text.
SCHEMA:
{schema}
QUESTION: {q}"""

_gold_schema_cache = None

# the 20 gold objects the agent is allowed to query (same list the model
# logging requests grants for) - used to describe the schema to the SQL LLM
_GOLD_OBJECTS = [
    "dim_customer", "dim_date", "dim_destination", "dim_hotel", "dim_supplier",
    "fact_booking", "fact_booking_item", "fact_payment", "fact_review",
    "kpi_as_of_date", "kpi_definitions",
    "v_total_bookings", "v_booked_revenue", "v_avg_booking_value",
    "v_cancellation_rate", "v_cash_collected", "v_refunds_paid",
    "v_outstanding_balance", "v_avg_rating", "v_supplier_contribution",
]


def gold_schema_description():
    """One-line-per-table description of the gold schema, cached, for the SQL-writing LLM.

    Built from catalog metadata via spark.table(...).schema, NOT from
    {catalog}.information_schema: on serverless compute a catalog-scoped
    information_schema query is planned against the SYSTEM catalog, and a
    fresh serving-endpoint service principal has no USE CATALOG on system
    (it only carries the grants for the gold objects themselves).  Table
    metadata reads need no such grant, so this works for every future
    endpoint config version without extra permissions."""
    global _gold_schema_cache
    if _gold_schema_cache is None:
        parts = []
        for obj in _GOLD_OBJECTS:
            try:
                fields = _spark.table(f"{GOLD_SCHEMA}.{obj}").schema.fields
                cols = ", ".join(
                    f"{f.name} {f.dataType.simpleString()}" for f in fields
                )
                parts.append(f"{GOLD_SCHEMA}.{obj} ({cols})")
            except Exception as e:
                parts.append(f"{GOLD_SCHEMA}.{obj} (schema unavailable: {str(e)[:80]})")
        _gold_schema_cache = "\n".join(parts)
    return _gold_schema_cache


def _alternatives_sql(destination=None):
    """Deterministic read-only gold query for alternative destinations: packages
    offered, hotels, average rating and review count, excluding the current
    destination.  Validated by the gold_sql tool like every other query."""
    where = ""
    if destination:
        safe = str(destination).replace("'", "''")
        where = f"\nWHERE r.destination_name <> '{safe}'"
    return f"""
WITH rtg AS (
  SELECT d.destination_name, ROUND(AVG(fr.rating), 2) AS avg_rating, COUNT(*) AS review_count
  FROM {GOLD_SCHEMA}.fact_review fr
  JOIN {GOLD_SCHEMA}.dim_destination d ON d.destination_sk = fr.destination_sk
  GROUP BY d.destination_name
),
pkg AS (
  SELECT d.destination_name, COUNT(DISTINCT bi.product_name) AS packages
  FROM {GOLD_SCHEMA}.fact_booking_item bi
  JOIN {GOLD_SCHEMA}.fact_booking fb ON bi.booking_sk = fb.booking_sk
  JOIN {GOLD_SCHEMA}.dim_destination d ON d.destination_sk = fb.destination_sk
  WHERE bi.product_type = 'Package'
  GROUP BY d.destination_name
),
htl AS (
  SELECT destination_name, COUNT(*) AS hotels
  FROM {GOLD_SCHEMA}.dim_hotel
  GROUP BY destination_name
)
SELECT r.destination_name AS destination,
       COALESCE(p.packages, 0) AS packages_offered,
       COALESCE(h.hotels, 0) AS hotels,
       r.avg_rating, r.review_count
FROM rtg r
LEFT JOIN pkg p ON p.destination_name = r.destination_name
LEFT JOIN htl h ON h.destination_name = r.destination_name{where}
ORDER BY r.avg_rating DESC, r.review_count DESC
"""


def _fmt_booking(b, p):
    def money(v):
        try:
            return f"INR {float(v):,.2f}"
        except Exception:
            return f"{v}"

    lines_txt = "; ".join(
        f"{l.get('product_type')} {l.get('product_name')} (service date {l.get('service_start_date')}, "
        f"rate {l.get('rate_type') or 'n/a'}, value {money(l.get('net_amount'))})"
        for l in (b.get("lines") or [])
    )
    return "\n".join([
        f"Booking {b['booking_id']} (customer {b['customer_id']}, personal details masked)",
        f"Destination: {b['destination']}; booking type {b['booking_type']} (via {b['booking_channel']}); "
        f"status {b['booking_status']}.",
        f"Booked on {b['booking_date']}; travel date {b['travel_date']}.",
        f"{b['line_count']} booking line(s); total value {money(b['total_amount'])}; "
        f"rate type(s): {b['rate_types']}.",
        "Lines: " + (lines_txt if lines_txt else "(no line detail returned)"),
        f"Payments: {p.get('successful_payment_count', p['payment_count'])} successful payment(s) via "
        f"{p['payment_methods']} totalling {money(p['total_paid'])} (failed attempts: "
        f"{p.get('failed_attempts', 0)} - excluded from collected); refunded {money(p['total_refunded'])}; "
        f"first payment {p['first_payment_date']}.",
        f"Outstanding balance: {money(p.get('outstanding_balance', 0))} (booking value "
        f"{money(p.get('booking_value', b['total_amount']))} less successfully collected).",
    ])


@mlflow.trace(name="analytics_agent", span_type="AGENT")
def analytics_node(state: AgentState):
    msgs, evidence, tool_calls, errors = [], [], [], []
    res = {}
    cid, bid = state.get("customer_id"), state.get("booking_id")
    intents = state.get("intents") or []

    if "aggregate" in intents and bid is None and cid is None:
        # aggregate business question / alternative destinations -> read-only SQL tool
        failures = []
        out = None
        for _attempt in range(2):          # one retry with the error fed back to the LLM
            try:
                prompt = _SQL_GEN_PROMPT.format(
                    gold=GOLD_SCHEMA, schema=gold_schema_description(), q=state["request"]
                )
                if failures:
                    prompt += "\nA previous attempt failed with: " + failures[-1] + "\nFix the query."
                sql = llm(prompt)
                out = gold_sql(sql)
                break
            except Exception as e:
                failures.append(str(e)[:300])
        if out is not None:
            tool_calls.append({"agent": "analytics", "tool": "gold_sql",
                               "args": {"sql": out["validated_sql"]}, "ok": True})
            res = {"aggregate": out}
            evidence.append({
                "tag": "internal_data",
                "source": f"read-only SQL tool restricted to {GOLD_SCHEMA}: {out['validated_sql'][:200]}",
                "content": mask_pii(json.dumps(out["rows"], default=str))[:800],
            })
            msgs.append({"role": "analytics",
                         "content": mask_pii(f"aggregate query returned {out['n_rows']} row(s) from {GOLD_SCHEMA}")})
        else:
            errors.append(f"read-only SQL tool rejected/failed: {failures[-1] if failures else 'unknown'}")
            res = {"aggregate_error": failures[-1] if failures else "unknown"}
    elif bid is not None and cid is not None:
        # personal booking / payment lookup -> ONLY the Unity Catalog functions
        try:
            b = uc_booking_facts(cid, bid)
            tool_calls.append({"agent": "analytics", "tool": f"{OPS_SCHEMA}.get_booking_facts",
                               "args": {"booking_id": bid, "customer_id": cid}, "ok": b is not None})
            p = uc_payment_facts(cid, bid)
            tool_calls.append({"agent": "analytics", "tool": f"{OPS_SCHEMA}.get_payment_facts",
                               "args": {"booking_id": bid, "customer_id": cid}, "ok": p is not None})
            if b is None:
                refusal = (
                    f"Booking {bid} does not exist or does not belong to customer {cid}. "
                    "TravelCo returns booking details only when the booking ID and the "
                    "customer ID belong together, so no details can be shared."
                )
                errors.append(refusal)
                res = {"refused": True, "text": refusal}
                msgs.append({"role": "analytics", "content": mask_pii(refusal)})
            else:
                text = _fmt_booking(b, p)
                res = {"refused": False, "text": text, "booking": b, "payment": p}
                evidence.append({
                    "tag": "internal_data",
                    "source": (f"Unity Catalog functions {OPS_SCHEMA}.get_booking_facts and "
                               f"{OPS_SCHEMA}.get_payment_facts over {GOLD_SCHEMA} "
                               f"(booking {bid}, customer {cid}; ownership verified)"),
                    "content": text,
                })
                msgs.append({"role": "analytics", "content": mask_pii(text)})
        except Exception as e:
            errors.append(f"analytics agent failed: {e}")
            res = {"error": str(e)}
    else:
        res = {"skipped": "booking ID and customer ID are required before any TravelCo booking data can be shown"}
        msgs.append({"role": "analytics", "content": res["skipped"]})

    # ---- alternatives recommendation data (packages, hotels, ratings from gold),
    #      runs alongside the personal lookup / aggregate answer when the request
    #      asks for alternative destinations or packages
    if "alternatives" in intents:
        dest = (res.get("booking") or {}).get("destination")
        try:
            out = gold_sql(_alternatives_sql(dest))
            res["alternatives"] = out
            tool_calls.append({"agent": "analytics", "tool": "gold_sql",
                               "args": {"purpose": "alternative destinations: packages, hotels, ratings",
                                        "excluded_destination": dest}, "ok": True})
            evidence.append({
                "tag": "internal_data",
                "source": (f"read-only SQL tool restricted to {GOLD_SCHEMA}: alternative "
                           "destinations - packages offered, hotels, average rating, "
                           "review count (current destination excluded)"),
                "content": mask_pii(json.dumps(out["rows"], default=str))[:800],
            })
            msgs.append({"role": "analytics",
                         "content": mask_pii(f"alternatives query returned {out['n_rows']} destination(s) from {GOLD_SCHEMA}")})
        except Exception as e:
            errors.append(f"alternatives query failed: {e}")
            res["alternatives_error"] = str(e)[:300]

    return {"results": {"analytics": res}, "evidence": evidence,
            "messages": msgs, "tool_calls": tool_calls, "errors": errors}


# ---------------------------------------------------------------------------
# Knowledge Agent (the RAG agent from Task 8)
# ---------------------------------------------------------------------------
KNOWLEDGE_RULES = """You are TravelCo's internal Knowledge Agent answering customer-service employee questions.
Rules:
1. Answer ONLY from the CONTEXT PASSAGES below. Never use outside knowledge.
2. Support every factual statement with a citation in the form [doc_id, section], e.g. [POL-CXL-004, section 3].
3. If the passages do not contain the answer, reply exactly: "The documents do not contain an answer to this question." and briefly say what is missing.
4. Conflict handling. ALWAYS compare every Customer FAQ (FAQ-001) passage in the context with the formal policies: if they state different values or timeframes for the same question, that IS a conflict and you MUST disclose it. For every conflict: (a) quote both conflicting values with their citations, (b) state that the document precedence rule - itself stated in the policies ([POL-CXL-004, section 1] and [POL-RFD-002, section 1]) - makes the formal policy prevail over the Customer FAQ, marketing material and verbal statements, and (c) give the policy value as the valid answer. Even when the wordings differ (for example one passage says refunds are 'initiated within X business days' and another says refunds are 'processed within Y business days'), if X and Y are different durations for the same process, that IS still a conflict: quote both, disclose, and apply the precedence rule. Never silently ignore a differing FAQ value.
5. Do not invent rules, numbers, fees or exceptions."""


def _policy_question(state):
    """Canonical retrieval question for action intents and date-change questions
    (better retrieval than the raw request); otherwise the raw request is used."""
    pa = state.get("pending_action")
    req = state["request"] or ""
    if pa == "CANCEL_BOOKING" or (pa is None and re.search(r"cancel|cancell", req, re.I) and not re.search(r"right|faq says", req, re.I)):
        return ("What are the cancellation rules and charges for each kind of booking line - "
                "hotel rooms (Refundable and Non-refundable rates), packages and activities - "
                "when is a cancellation free of charge, how are the total cancellation charge "
                "and the refund calculated, and when are approved refunds initiated and paid?")
    if pa == "CHANGE_BOOKING" or (pa is None and re.search(r"change\s+(the\s+)?(travel\s+)?dates?|change my dates", req, re.I)):
        return "Can a customer change the travel dates of a confirmed booking, and under what conditions and charges?"
    if pa == "REQUEST_REFUND":
        return "What are TravelCo's refund rules, timelines and amounts for cancelled bookings?"
    return req


@mlflow.trace(name="tool:knowledge_llm", span_type="TOOL")
def knowledge_llm(question, passages):
    ctx = "\n\n".join(
        f"[{p['doc_id']} | {p['title']} | section: {p['section']}]\n{p['text']}"
        for p in passages
    )
    prompt = (
        f"{KNOWLEDGE_RULES}\n\nCONTEXT PASSAGES:\n{ctx}\n\nQUESTION: {question}\n\n"
        "First write 'COMPARISON:' - list every retrieved passage relevant to the question (doc_id, section, what it states) "
        "and explicitly note any differing values between FAQ-001 and the formal policies. "
        "Then write 'FINAL ANSWER:' - apply rules 1-5 and cite [doc_id, section] for each statement."
    )
    return llm(prompt)


@mlflow.trace(name="knowledge_agent", span_type="AGENT")
def knowledge_node(state: AgentState):
    msgs, evidence, tool_calls, errors = [], [], [], []
    question = _policy_question(state)
    res = {}
    try:
        passages = retrieve_policy(question)
        tool_calls.append({"agent": "knowledge",
                           "tool": f"retrieve_policy (Vector Search on {VS_INDEX_NAME})",
                           "args": {"question": mask_pii(question), "k": TOP_K},
                           "ok": bool(passages)})
        answer = knowledge_llm(question, passages)
        for p in passages:
            evidence.append({
                "tag": "internal_policy",
                "source": f"[{p['doc_id']}, section {p['section']}] (similarity {float(p['score']):.2f})",
                "content": mask_pii(p["text"])[:500],
            })
        res = {"question": question, "answer": answer,
               "passages": [{"doc_id": p["doc_id"], "section": p["section"],
                             "score": float(p["score"])} for p in passages]}
        msgs.append({"role": "knowledge", "content": mask_pii(answer)[:1500]})
    except Exception as e:
        errors.append(f"knowledge agent failed: {e}")
        res = {"error": str(e)}

    # ---- second retrieval when alternatives are requested: the internal
    #      destination guidelines used for the recommendation
    if "alternatives" in (state.get("intents") or []):
        try:
            gq = ("Which alternative destinations does TravelCo's destination guidelines "
                  "recommend when a customer changes travel plans, and what are the best "
                  "months, traveller types and products for each destination?")
            gpassages = retrieve_policy(gq)
            tool_calls.append({"agent": "knowledge",
                               "tool": f"retrieve_policy (Vector Search on {VS_INDEX_NAME})",
                               "args": {"question": mask_pii(gq), "k": TOP_K},
                               "ok": bool(gpassages)})
            ganswer = knowledge_llm(gq, gpassages)
            for gp_ in gpassages:
                evidence.append({
                    "tag": "internal_policy",
                    "source": f"[{gp_['doc_id']}, section {gp_['section']}] (similarity {float(gp_['score']):.2f})",
                    "content": mask_pii(gp_["text"])[:500],
                })
            res["guidelines"] = {
                "question": gq, "answer": ganswer,
                "passages": [{"doc_id": gp_["doc_id"], "section": gp_["section"],
                              "score": float(gp_["score"])} for gp_ in gpassages],
            }
            msgs.append({"role": "knowledge", "content": mask_pii(ganswer)[:1500]})
        except Exception as e:
            errors.append(f"guidelines retrieval failed: {e}")
            res["guidelines_error"] = str(e)[:300]

    # ---- third retrieval for cancellation/refund requests: the refund timeline
    if state.get("pending_action") in ("CANCEL_BOOKING", "REQUEST_REFUND"):
        try:
            tq = ("What is the refund timeline: when are approved refunds initiated "
                  "after a cancellation is validated, and how long does the refund take "
                  "to post to the original payment method (cards, UPI, wallets)?")
            tpassages = retrieve_policy(tq)
            tool_calls.append({"agent": "knowledge",
                               "tool": f"retrieve_policy (Vector Search on {VS_INDEX_NAME})",
                               "args": {"question": mask_pii(tq), "k": TOP_K},
                               "ok": bool(tpassages)})
            tanswer = knowledge_llm(tq, tpassages)
            for tp_ in tpassages:
                evidence.append({
                    "tag": "internal_policy",
                    "source": f"[{tp_['doc_id']}, section {tp_['section']}] (similarity {float(tp_['score']):.2f})",
                    "content": mask_pii(tp_["text"])[:500],
                })
            res["refund_timeline"] = {
                "question": tq, "answer": tanswer,
                "passages": [{"doc_id": tp_["doc_id"], "section": tp_["section"],
                              "score": float(tp_["score"])} for tp_ in tpassages],
            }
            msgs.append({"role": "knowledge", "content": mask_pii(tanswer)[:1500]})
        except Exception as e:
            errors.append(f"refund timeline retrieval failed: {e}")
            res["refund_timeline_error"] = str(e)[:300]
    return {"results": {"knowledge": res}, "evidence": evidence,
            "messages": msgs, "tool_calls": tool_calls, "errors": errors}


# ---------------------------------------------------------------------------
# Research Agent (Wikipedia + web search, only for current public information)
# ---------------------------------------------------------------------------
@mlflow.trace(name="tool:research_llm", span_type="TOOL")
def research_llm(query, wiki, web):
    results = json.dumps([{"title": r["title"], "url": r["source"], "snippet": r["snippet"]}
                         for r in (wiki + web)], default=str)
    prompt = (
        f"You are TravelCo's Research Agent. Below are search results retrieved for a question.\n\n"
        "RULES:\n"
        "1. Answer ONLY from the SEARCH RESULTS below.\n"
        "2. Start with a DIRECT, CONCISE answer to the question (1-3 sentences). Add detail "
        "only where it is genuinely relevant to what was asked.\n"
        "3. Cite every statement as a markdown link [title](url), using the exact url of the "
        "search result it came from; when a result shows a publication or update date, "
        "include that date in the citation.\n"
        "4. Keep the answer focused on what was asked - no boilerplate, no unsolicited "
        "advice or recommendations, no repeating the question.\n"
        "5. If the results partially answer the question, give the partial answer with citations "
        "and state exactly what is missing.\n"
        "6. If nothing in the results is relevant, reply exactly: \"The search results do not "
        "contain an answer to this question.\" and briefly say what is missing.\n\n"
        f"QUESTION: {query}\n\nSEARCH RESULTS:\n{results}"
    )
    return llm(prompt)


def _research_query(state):
    """Extract the current-public-information sub-question from the request
    (drop the personal booking/policy clauses) so the search tools get a clean query."""
    req = state["request"] or ""
    # alternatives recommendation: research the current public situation of the
    # candidate destinations returned by the gold alternatives query
    if "alternatives" in (state.get("intents") or []):
        an = ((state.get("results") or {}).get("analytics") or {})
        rows = ((an.get("alternatives") or {}).get("rows")) or []
        dests = [str(r.get("destination")) for r in rows[:3] if r.get("destination")]
        if dests:
            return ("latest current public travel information for tourists visiting "
                    + ", ".join(dests) + ": climate and best months to visit, major "
                    "events and festivals, and visa and entry requirements")
    clauses = re.split(r"[,;.?\n]+", req)
    keep = [c for c in clauses if re.search(
        r"\b(latest|current|recent|news|weather|events?|advisory|outbreak|public|"
        r"happening|visa)\b", c, re.I)]
    q = " ".join(keep) if keep else req
    q = re.sub(r"(?i)^\s*(and\s+)?(what\s+is|what's|tell\s+me\s+about|show\s+me)\s+", "", q.strip())
    return q.strip() or req


@mlflow.trace(name="research_agent", span_type="AGENT")
def research_node(state: AgentState):
    msgs, evidence, tool_calls, errors = [], [], [], []
    query = _research_query(state)
    res = {}
    try:
        # alternatives recommendation: one focused search per candidate destination
        queries = [query]
        if "alternatives" in (state.get("intents") or []):
            an = ((state.get("results") or {}).get("analytics") or {})
            rows = ((an.get("alternatives") or {}).get("rows")) or []
            dests = [str(r.get("destination")) for r in rows[:3] if r.get("destination")]
            if dests:
                queries = [
                    f"{d} for tourists: climate and best months to visit, major events "
                    f"and festivals, and visa and entry requirements" for d in dests
                ]
        wiki, web = [], []
        for qq in queries:
            wiki += wikipedia_search(qq)
            web += web_search(qq)
        tool_calls.append({"agent": "research", "tool": "wikipedia_search",
                           "args": {"queries": [mask_pii(q) for q in queries]}, "ok": bool(wiki)})
        tool_calls.append({"agent": "research", "tool": "web_search",
                           "args": {"queries": [mask_pii(q) for q in queries]}, "ok": bool(web)})
        answer = research_llm(" / ".join(queries), wiki, web)
        for r in (wiki + web)[:6]:
            evidence.append({
                "tag": "external_research",
                "source": r["source"],
                "content": mask_pii(f"{r['title']} - {r['snippet']}")[:500],
            })
        res = {"query": query, "wiki": wiki, "web": web, "answer": answer,
               "retrieved_on": datetime.date.today().isoformat()}
        msgs.append({"role": "research", "content": mask_pii(answer)[:1500]})
    except Exception as e:
        errors.append(f"research agent failed: {e}")
        res = {"error": str(e)}
    return {"results": {"research": res}, "evidence": evidence,
            "messages": msgs, "tool_calls": tool_calls, "errors": errors}


# ---------------------------------------------------------------------------
# Execute-action node (runs only after explicit confirmation)
# ---------------------------------------------------------------------------
@mlflow.trace(name="execute_action", span_type="AGENT")
def execute_action_node(state: AgentState):
    msgs, evidence, tool_calls, errors = [], [], [], []
    cid, bid = state.get("customer_id"), state.get("booking_id")
    action = state.get("pending_action") or "ACTION"
    res = {}
    # re-verify ownership with the Unity Catalog function before anything is written
    b = uc_booking_facts(cid, bid) if (cid is not None and bid is not None) else None
    tool_calls.append({"agent": "execute_action", "tool": f"{OPS_SCHEMA}.get_booking_facts",
                       "args": {"booking_id": bid, "customer_id": cid}, "ok": b is not None})
    if b is None:
        msg = (f"Action NOT executed: booking {bid} does not exist or does not belong to "
               f"customer {cid} (ownership re-check failed).")
        errors.append(msg)
        res = {"status": "refused", "text": msg}
        msgs.append({"role": "execute_action", "content": msg})
    else:
        p = uc_payment_facts(cid, bid)
        impact = (state.get("results") or {}).get("analytics", {}).get("text") or _fmt_booking(b, p)
        knowledge_answer = (state.get("results") or {}).get("knowledge", {}).get("answer", "")
        details = json.dumps({"scenario": state.get("scenario", ""),
                              "confirmed": True,
                              "policy_summary": knowledge_answer[:600]}, default=str)
        rr = request_simulated_action(cid, bid, action, impact, details)
        tool_calls.append({"agent": "execute_action", "tool": "request_simulated_action",
                           "args": {"booking_id": bid, "customer_id": cid, "action_type": action},
                           "ok": True})
        msg = (f"Simulated {action} request recorded in {OPS_SCHEMA}.agent_action_requests "
               f"(request_id {rr['request_id']}). No booking or payment data was changed - "
               "the action is SIMULATED.")
        res = {"status": "SIMULATED", "text": msg, "request": rr}
        evidence.append({"tag": "internal_data",
                         "source": f"{OPS_SCHEMA}.agent_action_requests (simulated action log, request_id {rr['request_id']})",
                         "content": mask_pii(impact)[:600]})
        msgs.append({"role": "execute_action", "content": mask_pii(msg)})
    return {"results": {"action": res}, "evidence": evidence,
            "messages": msgs, "tool_calls": tool_calls, "errors": errors}


# ---------------------------------------------------------------------------
# Response synthesis (labelled sections, references, explicit uncertainty)
# ---------------------------------------------------------------------------
_ESTIMATE_PROMPT = """You compute an ESTIMATE of the cancellation charge and the refund for a TravelCo booking.
Use ONLY the booking facts and the policy text below - never outside knowledge.
BOOKING FACTS (Unity Catalog functions over the gold warehouse):
{facts}
INTERNAL POLICY (authoritative; FAQ values that conflict with it do not apply):
{policy}
Requested cancellation date: {cancel_date}
Rules:
1. Apply the policy rules per booking line: rooms by rate type and notice before check-in, packages by notice before package start, activities by notice before the activity date.
2. Total cancellation charge = the sum of the per-line charges. Refund = total amount successfully collected (failed attempts are never refunded) minus the total cancellation charge, never less than zero.
3. Show the per-line calculation, then the total charge and the refund.
4. Cite the policy sections used for each rule as [doc_id, section].
5. State the refund timeline (when approved refunds are initiated and typical posting times).
6. Label every figure clearly as an ESTIMATE and end with one sentence on what could change the final numbers.
Return the estimate only."""

_ALTERNATIVES_PROMPT = """You are TravelCo's assistant. Combine THREE evidence types to suggest suitable
alternative destinations or packages for a customer who is cancelling a trip
(planned travel month: {travel_month}).
1) Internal destination guidelines (authoritative for TravelCo preferences):
{guidelines}
2) TravelCo gold data (packages offered, hotels, average rating, review count per destination):
{gold_rows}
3) External research (current public information):
{research}
Rules:
1. Suggest 2-3 destinations or packages, each justified by all evidence types that support it.
2. For each suggestion keep the evidence types separate: cite guideline sections as [doc_id, section], gold figures as (gold data), and public sources as [source: ...].
3. Do not invent facts beyond the three inputs.
4. End with one line on what should be verified before rebooking.
Return the recommendation only."""

_MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], 1)}


def _cancel_date(request_text):
    """Extract a stated cancellation date ('would cancel on 21 December 2026')."""
    m = re.search(r"cancel\w*\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", request_text or "", re.I)
    if m:
        mo = _MONTHS.get(m.group(2).lower())
        if mo:
            return f"{int(m.group(3)):04d}-{mo:02d}-{int(m.group(1)):02d}"
    return None


def _rows_to_md(rows, max_rows=25):
    """Render tool query results as a compact markdown table instead of raw JSON."""
    rows = list(rows or [])
    if not rows:
        return "(no rows returned)"
    cols = []
    for r in rows:
        for k in (r.keys() if isinstance(r, dict) else []):
            if k not in cols:
                cols.append(k)

    def _cell(v):
        if isinstance(v, float):
            return f"{v:,.2f}"
        return str(v)

    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join([" --- "] * len(cols)) + "|",
    ]
    lines += ["| " + " | ".join(_cell(r.get(c)) for c in cols) + " |" for r in rows[:max_rows]]
    if len(rows) > max_rows:
        lines.append(f"(and {len(rows) - max_rows} more rows)")
    return "\n".join(lines)


def _final_answer(text):
    """Policy answers are generated as 'COMPARISON: ...' followed by
    'FINAL ANSWER: ...' (markdown bold variants included) - the visible
    answer keeps only the FINAL ANSWER part (the working COMPARISON stays
    in messages/evidence)."""
    m = re.search(r"(?is)\**\s*FINAL\s+ANSWER\s*\**\s*:?\s*(?=\S)(.+)$", text or "")
    return m.group(1).strip() if m else (text or "")


@mlflow.trace(name="synthesize_response", span_type="CHAIN")
def synthesize_node(state: AgentState):
    results = state.get("results") or {}
    an = results.get("analytics") or {}
    kn = results.get("knowledge") or {}
    rs = results.get("research") or {}
    parts = []

    # ---- Booking facts (TravelCo data) - shown ONLY when the analytics side
    #      actually produced content (lookup, refusal, aggregate or error);
    #      empty placeholder sections are never attached
    if an.get("refused"):
        parts.append("\n".join([
            "## Booking facts (TravelCo data)",
            an["text"],
        ]))
    elif an.get("text"):
        parts.append("\n".join([
            "## Booking facts (TravelCo data)",
            an["text"],
            "References: dev.ops.get_booking_facts / dev.ops.get_payment_facts over the gold "
            "warehouse (booking ownership verified by the UC function).",
        ]))
    elif an.get("aggregate"):
        parts.append("\n".join([
            "## Booking facts (TravelCo data)",
            _rows_to_md(an["aggregate"]["rows"]),
            "References: dev.gold objects only (validated read-only SQL tool; figures are "
            "as of the KPI as-of date).",
        ]))
    elif an.get("aggregate_error"):
        parts.append("\n".join([
            "## Booking facts (TravelCo data)",
            "The read-only SQL tool did not answer: " + str(an["aggregate_error"]),
        ]))
    elif state.get("clarification_needed"):
        parts.append(
            "## Booking facts (TravelCo data)\n"
            "No TravelCo booking data was retrieved: please provide BOTH your customer ID "
            "and the booking ID so TravelCo can verify the booking belongs to you."
        )

    # ---- Policy (internal documents) - shown only when the knowledge agent ran.
    #      When the documents do not contain the answer and no other agent
    #      produced content, ONE clean polite refusal is shown instead of the
    #      raw COMPARISON/FINAL ANSWER dump.
    kn_fa = _final_answer(kn.get("answer") or "")
    docs_lack_answer = bool(re.search(
        r"(?i)documents\s+do\s+not\s+contain\s+an\s+answer",
        re.sub(r"[*_`]", "", kn_fa[:300]),
    ))
    if (
        kn.get("answer")
        and docs_lack_answer
        and not an
        and not rs.get("answer")
    ):
        parts.append("\n".join([
            "Sorry, I don't have the information to answer that.",
            "",
            "I can help with TravelCo **bookings and payments** (quote a booking ID + "
            "customer ID), **cancellation / refund / date-change requests** (impact is "
            "shown first and explicit confirmation is required), **internal policy "
            "questions**, **business figures** (revenue, ratings, trends) and "
            "**public travel research** (weather, best places, events, visa).",
        ]))
    elif kn.get("answer"):
        lines = [
            "## Policy (internal documents)",
            kn_fa,
        ]
        tl = kn.get("refund_timeline") or {}
        if tl.get("answer"):
            lines += [
                "Refund timeline (internal documents):",
                _final_answer(tl["answer"]),
            ]
        parts.append("\n".join(lines))

    # ---- External research - shown only when the research agent ran
    if rs.get("answer"):
        parts.append("\n".join([
            "## External research",
            rs["answer"],
            "Sources: inline links above (retrieved " + str(rs.get("retrieved_on") or "n/a")
            + "). Public information may be out of date - verify with official sources.",
        ]))

    # -- helpful pointer when only the knowledge agent could run (a greeting or a
    #    request outside the assistant's detected capabilities)
    if not parts and not rs and not state.get("pending_action"):
        parts.append(
            "What else I can do: quote a **booking ID + customer ID** for booking and "
            "payment facts; ask to **cancel a booking** (the impact is shown first and "
            "explicit confirmation is required before a SIMULATED request); or ask for "
            "**alternative destinations** combining internal guidelines, gold data and "
            "public research."
        )

    # ---- Estimated cancellation charge and refund (clearly labelled ESTIMATE)
    if (
        state.get("pending_action") == "CANCEL_BOOKING"
        and an.get("booking") is not None
        and an.get("payment") is not None
        and kn.get("answer")
        and (results.get("action") or {}).get("status") != "SIMULATED"
    ):
        try:
            tl = (kn.get("refund_timeline") or {}).get("answer") or ""
            est = llm(_ESTIMATE_PROMPT.format(
                facts=an.get("text") or "",
                policy=(kn.get("answer") or "")
                       + ("\n\nRefund timeline (internal documents):\n" + tl if tl else ""),
                cancel_date=_cancel_date(state.get("request")) or "(not stated in the request)",
            ))
            parts.append("\n".join([
                "## Estimated cancellation charge and refund (ESTIMATE)",
                est,
                "References: booking and payment facts from the Unity Catalog functions "
                "dev.ops.get_booking_facts and dev.ops.get_payment_facts (gold warehouse); "
                "policy rules cited inline as [doc_id, section].",
                "Uncertainty: an ESTIMATE computed from the current gold build and the "
                "retrieved policy text; the service team validates the final charge before "
                "any refund is initiated.",
            ]))
        except Exception as e:
            parts.append("## Estimated cancellation charge and refund (ESTIMATE)\n"
                         "The estimate could not be computed: " + str(e)[:200])

    # ---- Suggested alternatives: guidelines + gold data + external research,
    #      each evidence type kept separate with its own references
    alt = an.get("alternatives") or {}
    gl = kn.get("guidelines") or {}
    # Suggested alternatives are appended ONLY when the user actually asked for
    # alternatives - never bolted onto research-only answers such as weather questions
    if "alternatives" in (state.get("intents") or []) and (
        alt.get("rows") or gl.get("answer") or rs.get("answer")
    ):
        alines = ["## Suggested alternatives (recommendation)"]
        try:
            td = str(((an.get("booking") or {}).get("travel_date")) or "")
            travel_month = td[:7] or "the customer's planned travel month"
            rec = llm(_ALTERNATIVES_PROMPT.format(
                travel_month=travel_month,
                guidelines=(gl.get("answer") or "(not available)")[:2000],
                gold_rows=json.dumps(alt.get("rows") or [], default=str)[:1200],
                research=(rs.get("answer") or "(not available)")[:2000],
            ))
            alines += [rec]
        except Exception:
            pass
        if gl.get("answer"):
            alines += [
                "From TravelCo's internal destination guidelines:",
                gl["answer"],
                "References: internal guideline passages retrieved from the RAG store "
                "([doc_id, section]; see the Evidence list of this run).",
            ]
        if alt.get("rows"):
            alines += [
                "From TravelCo gold data (packages offered, hotels, ratings):",
                json.dumps(alt["rows"], default=str)[:1500],
                "References: read-only SQL over dev.gold (fact_review, fact_booking_item, "
                "fact_booking, dim_hotel, dim_destination) - current gold build.",
                "Uncertainty: figures reflect the bookings and reviews in the current gold build.",
            ]
        if rs.get("answer"):
            alines += [
                "From external research (retrieved " + str(rs.get("retrieved_on") or "n/a") + "):",
                rs["answer"],
                "References: public web sources cited inline; see the Evidence list of this run.",
            ]
        parts.append("\n".join(alines))

    # ---- Requested action: impact + explicit confirmation (never auto-execute)
    confirmation_required = False
    if state.get("pending_action") and not state.get("confirmed"):
        confirmation_required = True
        impact_text = an.get("text") or ""
        policy_text = kn.get("answer") or ""
        parts.append("\n".join([
            "## Requested action - impact and confirmation",
            "TravelCo never executes cancellations, refunds or changes automatically.",
            "Impact of the requested " + str(state.get("pending_action")) + ":",
            impact_text or ("The booking details could not be verified - please provide the "
                            "booking ID and the customer ID."),
            "Policy terms that apply (from the Policy section above):",
            (policy_text[:1500] if policy_text else "n/a"),
            "Please reply with an explicit confirmation (for example: 'I confirm the "
            "cancellation of booking 398') if you want to proceed. Nothing has been changed yet.",
        ]))

    act = results.get("action") or {}
    if act.get("status") == "SIMULATED":
        parts.append("\n".join([
            "## Action taken (SIMULATED)",
            act["text"],
            "Even after your confirmation, TravelCo's assistant writes only a SIMULATED "
            "request to " + OPS_SCHEMA + ".agent_action_requests. A human operations agent "
            "executes the real change through the internal system. No booking or payment "
            "data was changed.",
        ]))

    final_answer = "\n\n".join(parts)
    return {
        "final_answer": final_answer,
        "confirmation_required": confirmation_required,
        "messages": [{"role": "assistant", "content": mask_pii(final_answer)}],
    }


# ---------------------------------------------------------------------------
# Graph construction and entry point
# ---------------------------------------------------------------------------
def build_graph():
    """Supervisor -> (Analytics | Knowledge | Research | execute_action) -> synthesize."""
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("analytics", analytics_node)
    g.add_node("knowledge", knowledge_node)
    g.add_node("research", research_node)
    g.add_node("execute_action", execute_action_node)
    g.add_node("synthesize", synthesize_node)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        _route,
        {"analytics": "analytics", "knowledge": "knowledge", "research": "research",
         "execute_action": "execute_action", "synthesize": "synthesize", END: END},
    )
    for n in ("analytics", "knowledge", "research", "execute_action"):
        g.add_edge(n, "supervisor")
    g.add_edge("synthesize", END)
    return g.compile()


@mlflow.trace(name="multi_agent_request", span_type="CHAIN")
def run_request(user_text, confirmed=False, prior_state=None, scenario=""):
    """Run one request through the multi-agent graph.

    Returns the final state, including: messages, request, intents, plan,
    tool_calls, evidence (tagged internal_data / internal_policy /
    external_research with source references), errors, confirmation_required,
    final_answer and the MLflow trace_id.
    """
    if _graph is None:
        raise RuntimeError("agent not initialised - call agent.init(spark) first")
    prior = prior_state or {}
    # NOTE: prior_state carries ONLY the conversation's confirmation context
    # (booking/customer ids and a pending action).  Routing state (intents,
    # plan, results) is NEVER carried across turns: detect() re-runs for every
    # request so each question is planned and answered on its own merits -
    # carrying results made the assistant replay the previous answer.
    init_state = {
        "messages": [{"role": "user", "content": mask_pii(user_text)}],
        "request": mask_pii(user_text),
        "scenario": scenario,
        "confirmed": confirmed,
        "customer_id": prior.get("customer_id"),
        "booking_id": prior.get("booking_id"),
        "pending_action": prior.get("pending_action"),
    }
    final = _graph.invoke(init_state, config={"recursion_limit": 30})
    try:
        mlflow.flush_trace_async_logging()
    except Exception:
        pass
    try:
        final["trace_id"] = mlflow.get_active_trace_id() or mlflow.get_last_active_trace_id()
    except Exception:
        final["trace_id"] = None
    return final


def get_trace_link(trace_id=None):
    """Deep link to the MLflow trace of a request (routing + tool spans)."""
    if trace_id is None:
        try:
            trace_id = mlflow.get_last_active_trace_id()
        except Exception:
            trace_id = None
    if not trace_id or not _experiment_id:
        return "(trace link not available)"
    host = _workspace().config.host.rstrip("/")
    return f"{host}#mlflow/experiments/{_experiment_id}/traces/{trace_id}"


def list_traces(limit=20):
    """Most recent MLflow traces of the agent experiment (for verification)."""
    from mlflow import MlflowClient

    client = MlflowClient()
    traces = client.search_traces(
        locations=[_experiment_id], max_results=limit,
        order_by=["attributes.timestamp DESC"],
    )
    return [{"trace_id": t.info.trace_id,
             "name": getattr(t.info, "request_id", None) or "multi_agent_request",
             "spans": len(t.data.spans or [])} for t in traces]
