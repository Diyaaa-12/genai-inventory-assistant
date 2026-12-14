"""Phase 4 tests: policies/RAG, tool registry, approvals and roles, agent loop, guardrails, fallback.

Agent tests use a scripted FakeLLM (no network, no API key). They run on a copy of the
trained database, so run scripts/seed.py and scripts/train.py first.
"""
from __future__ import annotations

import json
import shutil

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.agents.coordinator import ask
from inventory_ai.agents.guardrails import check_grounding, extract_numbers
from inventory_ai.agents.llm import LLMReply, LLMUnavailable, ToolCall
from inventory_ai.agents.loop import run_agent
from inventory_ai.agents.tools import REGISTRY, ForecastOut, ToolContext, _model_used, execute
from inventory_ai.agents.trace_text import SENTENCES, describe_arguments, describe_result
from inventory_ai.approvals import ApprovalError, create_request, decide
from inventory_ai.auth import authenticate
from inventory_ai.db.models import AuditLog, Base, Decision, Item, PurchaseRequest
from inventory_ai.db.session import make_engine
from inventory_ai.rag import documents
from inventory_ai.rag.evaluation import evaluate
from inventory_ai.rag.retriever import get_retriever

DB_FILE = config.DATA_DIR / "inventory.db"
needs_db = pytest.mark.skipif(not DB_FILE.exists() or not any(config.MODELS_DIR.glob("demand_xgb_v*")),
                              reason="run scripts/seed.py and scripts/train.py first")


@pytest.fixture()
def engine(tmp_path):
    copy = tmp_path / "inventory.db"
    shutil.copy(DB_FILE, copy)
    eng = make_engine(f"sqlite:///{copy.as_posix()}")
    Base.metadata.create_all(eng)
    return eng


def ctx_for(engine, username="admin", role="admin", dept=None, scope=None):
    return ToolContext(engine, username, role, dept, scope)


class FakeLLM:
    """Plays back a fixed list of replies, like a recorded conversation."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        if not self.replies:
            raise LLMUnavailable("script finished")
        return self.replies.pop(0)


def tool_call(name, args, id_="c1"):
    return LLMReply(None, [ToolCall(id_, name, json.dumps(args))])


# ------------------------------------------------------------ policies and RAG

def test_policies_have_versions_and_rules():
    chunks = documents.load_chunks()
    assert len({c.doc_id for c in chunks}) == 10
    assert all(c.version and c.effective_date for c in chunks)
    assert documents.service_levels() == {"FC": 0.98, "HK": 0.95, "FM": 0.90}
    assert documents.admin_threshold() == 25000


def test_changing_a_policy_changes_the_numbers(tmp_path):
    """Exam-day check: edit POL-001 and the planner's service level follows."""
    for p in config.POLICY_DIR.glob("*.md"):
        shutil.copy(p, tmp_path / p.name)
    f = tmp_path / "POL-001_service_levels.md"
    f.write_text(f.read_text(encoding="utf-8").replace("service_level.FC: 0.98", "service_level.FC: 0.99"),
                 encoding="utf-8")
    assert documents.service_levels(tmp_path)["FC"] == 0.99
    assert documents.corpus_fingerprint(tmp_path) != documents.corpus_fingerprint()


def test_retrieval_respects_department_filter():
    r = get_retriever("tfidf")
    hits = r.search("water treatment chemical storage limit", "FC", k=5)
    assert all(h.department in ("FC", "all") for h in hits)


def test_rag_retrieval_accuracy_tfidf():
    scores, table = evaluate(get_retriever("tfidf"))
    assert scores["n_questions"] == 20
    assert scores["hit@3"] >= 0.9, table[~table["hit@3"]]


# ------------------------------------------------------------ guardrails

def test_extract_numbers():
    assert [v for _, v in extract_numbers("Order 1,422 units (98%) by day 3")] == [1422, 98, 3]
    # Groq models write thousands with a narrow no-break space (U+202F): "5 664", "13 107.3".
    nnbsp = chr(0x202F)
    assert [v for _, v in extract_numbers(f"available 5{nnbsp}664, reorder point 13{nnbsp}107.3")] == [5664, 13107.3]
    # A normal space is NOT a separator: "18 200" stays two numbers (a date and a quantity, say).
    assert [v for _, v in extract_numbers("Dec 18 200 units")] == [18, 200]


def test_grounding_accepts_copied_numbers_and_flags_invented_ones():
    outputs = [{"order_qty": 1421.6, "service_level": 0.98, "date": "2026-12-18"}]
    assert check_grounding("Order 1,422 at 98% before 2026-12-18.", outputs).ok
    report = check_grounding("Order 1,422 plus 7,777 extra.", outputs)
    assert report.ungrounded == ["7,777"]


def test_share_rule_does_not_let_5_confirm_500():
    assert check_grounding("Service level 98%.", [{"service_level": 0.98}]).ok
    assert check_grounding("Order 500.", [{"criticality": 5}]).ungrounded == ["500"]


FC_OUTPUTS = [{"items": [{"sku": "FC01", "name": "Takeaway boxes", "available": 3736, "reorder_point": 3780.1},
                         {"sku": "FC02", "name": "Paper cups", "available": 5664, "reorder_point": 10109.9},
                         {"sku": "FC05", "name": "Paper straws", "available": 2997, "reorder_point": 6594.3}]},
              {"sku": "FC01", "name": "Takeaway boxes", "order_qty": 500, "order_value": 3250},
              {"total_shortages": 11}]


@pytest.mark.parametrize("answer, wrong", [
    # right: the number belongs to the item beside it
    ("Takeaway boxes (FC01): order 500 units worth 3,250.", []),
    ("Paper cups have 5,664 in stock against 10,110, and FC01 has 3,736.", []),
    ("FC01, FC02 and FC05 have 3,736, 5,664 and 2,997 in stock.", []),
    ("FC02 needs more than FC01, which has 3,736.", []),
    ("11 items are short, for example paper cups on 18-20 Dec 2026.", []),
    ("| SKU | Available |\n|---|---|\n| FC01 | 3,736 |\n| FC02 | 5,664 |", []),
    # wrong: a real number of FC01 written against other items
    ("Paper cups (FC02): order 500.", ["500 (FC02)"]),
    ("Order 500 of FC01, 500 of FC02.", ["500 (FC02)"]),
    ("FC01, FC02 and FC05 need 500 units.", ["500 (FC02, FC05)"]),
    ("FC01, FC02 and FC05 are low. Order 500 of each.", ["500 (FC02, FC05)"]),
    ("**Paper cups (FC02)**\n- Available: 5,664\n- Order: 500", ["500 (FC02)"]),
    ("| FC01 | 500 |\n| FC05 | 500 |", ["500 (FC05)"]),
])
def test_numbers_must_belong_to_the_item_beside_them(answer, wrong):
    report = check_grounding(answer, FC_OUTPUTS, "Convention: 18-20 Dec 2026")
    assert report.ungrounded == [] and report.wrong_item == wrong and report.ok == (not wrong)


def test_citations_must_match_retrieved_policies():
    retrieved = {("POL-002", "1.1")}
    assert check_grounding("Needs admin approval [POL-002 v1.1].", [], "", retrieved).ok
    # A live LLM answer once cited a policy it never retrieved; that must be flagged.
    report = check_grounding("Per the reorder rule [policy_doc v1.3] and [POL-002 v1.0].", [], "", retrieved)
    assert report.unknown_citations == ["policy_doc v1.3", "POL-002 v1.0"] and not report.ok
    # Same checks when the model uses a non-breaking hyphen, round brackets, or no version at all.
    nbh = chr(0x2011)
    report = check_grounding(f"See (POL{nbh}002 v1.1), POL{nbh}002 and POL-007.", [], "", retrieved)
    assert report.citations_checked == 3 and report.unknown_citations == ["POL-007"]
    assert check_grounding("[POL-FC-R1 v1.2]", [], "", retrieved).unknown_citations == ["POL-FC-R1 v1.2"]


def test_long_lists_are_shortened_for_the_llm_but_kept_in_full():
    from inventory_ai.agents.tools import MAX_LIST_ITEMS, ToolResult
    full = {"daily": [{"p50": i} for i in range(28)]}
    result = ToolResult("get_forecast", {}, True, full)
    text = result.as_message_content()
    assert f"{28 - MAX_LIST_ITEMS} more not shown (28 in total)" in text
    assert len(result.output["daily"]) == 28          # grounding still sees every day


# ------------------------------------------------------------ readable trace, model_used

def test_model_used_is_optional_so_old_responses_stay_valid():
    old = {"sku": "FC01", "total_p50": 10, "daily": [], "model_version": "demand_xgb_v2"}   # no model_used
    assert ForecastOut.model_validate(old).model_used is None
    assert _model_used("demand_xgb_v12") == "XGBoost"
    assert _model_used("demand_lightgbm_v1") == "demand_lightgbm"         # a model we have no name for yet


@needs_db
def test_every_tool_result_is_shown_as_a_sentence_not_as_json(engine):
    args = {"get_stock": {"department": "FC"}, "get_forecast": {"sku": "FC01"}, "get_lead_time": {"sku": "FC01"},
            "compute_reorder": {"sku": "FC01"}, "run_what_if": {"lead_time_delay_days": 2},
            "retrieve_policy": {"query": "who approves"}, "rank_shortages": {}, "get_audit_log": {},
            "create_purchase_request": {"sku": "FC01", "quantity": 500, "reason": "Needed for the convention"}}
    for name, sentence in SENTENCES.items():
        result = execute(REGISTRY[name], args[name], ctx_for(engine))
        assert result.ok, result.output
        text = describe_result(name, result.output)
        assert text == sentence(result.output) and not set('{}"') & set(text), text    # its own sentence, no JSON


def test_trace_text_for_unknown_tools_and_errors():
    # A tool added later has no sentence of its own, and a changed output must not stop the agent.
    assert describe_result("new_tool", {"late_orders": 4, "rows": [1, 2]}) == "late orders: 4 · rows: 2 entries"
    assert describe_result("get_stock", {"unexpected": 1}) == "unexpected: 1"
    assert describe_result("get_stock", {"error": "No item matches 'x'"}, ok=False).endswith("No item matches 'x'")
    assert describe_arguments({"sku": "FC01", "days": 14, "department": None}) == "item: FC01 · days: 14"


# ------------------------------------------------------------ tool registry

def test_every_tool_has_a_valid_schema():
    for tool in REGISTRY.values():
        s = tool.schema()
        assert s["function"]["name"] == tool.name and s["function"]["parameters"]["type"] == "object"
        assert tool.description


@needs_db
def test_tool_validation_roles_and_scope(engine):
    bad = execute(REGISTRY["get_forecast"], {"sku": "FC01", "days": 99}, ctx_for(engine))
    assert not bad.ok and "days" in bad.output["error"]
    viewer = execute(REGISTRY["create_purchase_request"], {"sku": "FC01", "quantity": 10, "reason": "need more boxes"},
                     ctx_for(engine, "viewer", "viewer"))
    assert not viewer.ok and "not allowed" in viewer.output["error"]
    scoped = execute(REGISTRY["get_stock"], {"sku": "HK01"}, ctx_for(engine, scope="FC"))
    assert not scoped.ok and "scoped to Food Court" in scoped.output["error"]
    ok = execute(REGISTRY["compute_reorder"], {"sku": "takeaway boxes"}, ctx_for(engine))
    assert ok.ok and ok.output["sku"] == "FC01"
    assert ok.output["reorder_point"] == pytest.approx(ok.output["lead_time_demand"] + ok.output["safety_stock"],
                                                       abs=0.2)


@needs_db
def test_sensitive_tool_only_creates_a_pending_request(engine):
    human_decisions = select(func.count()).select_from(Decision).where(Decision.synthetic.is_(False))
    with Session(engine) as s:
        before = s.scalar(human_decisions)
    res = execute(REGISTRY["create_purchase_request"],
                  {"sku": "FC01", "quantity": 500, "reason": "convention weekend shortage"},
                  ctx_for(engine, "fc_manager", "dept_manager", "FC"))
    assert res.ok and res.output["status"] == "PENDING"
    with Session(engine) as s:
        req = s.get(PurchaseRequest, res.output["request_id"])
        assert req.status == "PENDING" and req.decided_by is None
        assert s.scalar(human_decisions) == before                     # nothing was approved


# ------------------------------------------------------------ approvals and roles

@needs_db
def test_approval_roles_and_reasons(engine):
    human_decisions = select(func.count()).select_from(Decision).where(Decision.synthetic.is_(False))
    with Session(engine) as s:
        before = s.scalar(human_decisions)
        fc = authenticate(s, "fc_manager", "fc123")
        hk = authenticate(s, "hk_manager", "hk123")
        admin = authenticate(s, "admin", "admin123")
        crit = {"shortage_ratio": 0.4, "urgency": 1.5, "criticality": 5, "stockout_cost": 1000}
        small = create_request(s, 1, 500, "fc_manager", "test", crit)            # 500 x Rs 6.5 = 3,250
        big = create_request(s, 1, 5000, "fc_manager", "test", crit)             # Rs 32,500 > 25,000
        assert small.required_role == "dept_manager" and big.required_role == "admin"

        with pytest.raises(ApprovalError):
            decide(s, small.id, hk, True)                                        # wrong department
        with pytest.raises(ApprovalError):
            decide(s, big.id, fc, True)                                          # above the threshold
        with pytest.raises(ApprovalError):
            decide(s, small.id, fc, False, "")                                   # rejection needs a reason
        decide(s, small.id, fc, True)
        decide(s, big.id, admin, False, "Too much stock for the dry store")
        with pytest.raises(ApprovalError):
            decide(s, small.id, admin, False, "again")                           # already decided
        s.commit()
        assert s.scalar(human_decisions) == before + 2                 # both decisions saved for learning
        actions = set(s.scalars(select(AuditLog.action)))
        assert {"purchase_request_created", "purchase_request_approved", "purchase_request_rejected"} <= actions


# ------------------------------------------------------------ agent loop

@needs_db
def test_loop_plan_act_observe_answer(engine):
    llm = FakeLLM([tool_call("compute_reorder", {"sku": "FC01"}), None])
    ctx = ctx_for(engine)
    # The second reply is built after we know the tool's numbers (as a real LLM would copy them).
    first = execute(REGISTRY["compute_reorder"], {"sku": "FC01"}, ctx).output
    llm.replies[1] = LLMReply(f"Order {first['order_qty']:,.0f} takeaway boxes; reorder point "
                              f"{first['reorder_point']:,.1f}.")
    run = run_agent(llm, "Test", "system", "How many boxes?", [REGISTRY["compute_reorder"]], ctx)
    assert [t.kind for t in run.trace] == ["plan", "act", "observe", "answer"]
    assert check_grounding(run.answer, [r.output for r in run.results]).ok


@needs_db
def test_loop_stops_at_max_steps(engine):
    llm = FakeLLM([tool_call("get_stock", {"department": "FC"}, f"c{i}") for i in range(10)])
    run = run_agent(llm, "Test", "system", "loop forever", [REGISTRY["get_stock"]], ctx_for(engine), max_steps=3)
    assert run.stopped_early and run.steps_used == 3 and llm.calls == 3


@needs_db
def test_loop_refuses_tools_the_agent_does_not_have(engine):
    llm = FakeLLM([tool_call("create_purchase_request", {"sku": "FC01", "quantity": 1, "reason": "sneaky order"}),
                   LLMReply("done")])
    run = run_agent(llm, "Food Court Agent", "system", "order", [REGISTRY["get_stock"]], ctx_for(engine))
    assert not run.results[0].ok and "not available" in run.results[0].output["error"]


@needs_db
def test_coordinator_delegates_to_a_scoped_department_agent(engine):
    llm = FakeLLM([
        tool_call("ask_food_court_agent", {"question": "Check housekeeping tissue rolls"}),   # coordinator
        tool_call("get_stock", {"sku": "HK04"}),                                              # FC agent tries HK
        LLMReply("I can only see Food Court items."),                                          # FC agent answers
        LLMReply("The Food Court agent cannot see Housekeeping items."),                       # coordinator answers
    ])
    resp = ask("Check tissue rolls via the food court agent", engine, "admin", "admin", llm=llm)
    assert resp.mode == "llm"
    assert not any("{" in t.text for t in resp.trace)                      # no raw JSON in the trace
    nested = [t for t in resp.trace if t.depth == 1 and t.kind == "act"]
    assert nested and nested[0].tool == "get_stock" and not nested[0].ok   # scope guardrail held


@needs_db
def test_fallback_when_llm_unavailable(engine):
    count = select(func.count()).select_from(AuditLog).where(AuditLog.action == "assistant_answer")
    with Session(engine) as s:
        before = s.scalar(count)
    resp = ask("Food court stock is low, +20% attendance and 2 days delay", engine, "viewer", "viewer",
               llm=FakeLLM([]))
    assert resp.mode == "rule_based" and "script finished" in resp.fallback_reason
    tools = [r.tool for r in resp.results]
    assert tools[:5] == ["rank_shortages", "get_stock", "get_forecast", "retrieve_policy", "run_what_if"]
    assert resp.grounding.ok, resp.grounding.ungrounded
    assert not any("{" in t.text for t in resp.trace)                      # no raw JSON in the trace
    assert "create_purchase_request" not in tools                      # viewer did not ask for, and cannot raise, one
    with Session(engine) as s:
        assert s.scalar(count) == before + 1                               # the run was audited


@needs_db
def test_real_answer_that_gave_one_order_quantity_to_three_items_is_flagged(engine):
    """Live LLM run of 10 Dec 2026: compute_reorder ran for FC01 only, then 500 was given to all three items."""
    answer = ("| SKU | Item | Available | Reorder point |\n|---|---|---|---|\n| FC01 | Takeaway boxes | 3,736 pcs | 3,780.1 pcs |\n"
              "| FC02 | Paper cups | 5,664 pcs | 10,109.9 pcs |\n| FC05 | Paper straws | 2,997 pcs | 6,594.3 pcs |\n\n"
              "Create pending purchase requests for the three SKUs, each for the standard order quantity of 500 pcs.")
    llm = FakeLLM([
        tool_call("ask_food_court_agent", {"question": "Stock and orders for the convention weekend"}),
        tool_call("get_stock", {"department": "FC"}),
        tool_call("compute_reorder", {"sku": "FC01"}),
        LLMReply("Order 500 of each item, 7,777 in total."),        # the department agent's own text ...
        LLMReply(answer + " That is 7,777 in total."),
    ])
    r = ask("What should the food court order?", engine, "admin", "admin", llm=llm)
    assert r.grounding.wrong_item == ["500 (FC02, FC05)"] and not r.grounding.ok
    assert r.grounding.ungrounded == ["7,777"]                      # ... must not confirm an invented number


# ------------------------------------------------------------ Groq error handling (no network needed)

def _groq_error(status: int, message: str, code: str):
    import groq
    import httpx
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com"),
                              headers={"retry-after": "0"})
    cls = {429: groq.RateLimitError, 404: groq.NotFoundError}[status]
    return cls(message, response=response, body={"error": {"code": code, "message": message}})


class _RaisingCompletions:
    def __init__(self, error):
        self.error, self.calls = error, 0

    def create(self, **kwargs):
        self.calls += 1
        raise self.error


def _llm_raising(error):
    from types import SimpleNamespace
    from inventory_ai.agents.llm import GroqLLM
    llm = GroqLLM("test-key-not-real")
    completions = _RaisingCompletions(error)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return llm, completions


def test_daily_token_limit_fails_at_once_without_account_details():
    from inventory_ai.agents.llm import LLMUnavailable
    llm, completions = _llm_raising(_groq_error(
        429, "Rate limit reached in organization org_123 on tokens per day (TPD)", "rate_limit_exceeded"))
    with pytest.raises(LLMUnavailable) as info:
        llm.chat([{"role": "user", "content": "hi"}])
    assert completions.calls == 1                       # no pointless retries
    assert "daily" in str(info.value) and "org_" not in str(info.value)


def test_missing_model_gives_short_error_code():
    from inventory_ai.agents.llm import LLMUnavailable
    llm, _ = _llm_raising(_groq_error(404, "The model x does not exist, organization org_123", "model_not_found"))
    with pytest.raises(LLMUnavailable, match="404: model_not_found") as info:
        llm.chat([{"role": "user", "content": "hi"}])
    assert "org_" not in str(info.value)


@needs_db
def test_rule_based_answers_approval_questions_from_policy(engine):
    r = ask("Who has to approve an order worth 30,000 rupees?", engine, "admin", "admin", use_llm=False)
    assert "admin" in r.answer and "POL-002" in r.answer
    assert [x.tool for x in r.results] == ["retrieve_policy"]        # no shortage list for a policy question
    assert r.grounding.ok, (r.grounding.ungrounded, r.grounding.unknown_citations)
    small = ask("Who has to approve an order worth 10,000 rupees?", engine, "admin", "admin", use_llm=False)
    assert "department manager" in small.answer
