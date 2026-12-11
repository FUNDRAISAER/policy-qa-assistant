import json
from pathlib import Path

import pytest

from app.loader import load_chunks
from app.qa import NOT_FOUND, QAService, _clean, _parse_json
from app.retriever import Retriever, normalise

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def complete(self, system: str, user: str) -> str:
        return self.reply


def make_service(llm) -> QAService:
    return QAService(Retriever(load_chunks(POLICY_DIR)), llm)


def top_sections(question: str, k: int) -> list[tuple[str, str]]:
    retriever = Retriever(load_chunks(POLICY_DIR))
    return [(c.source, c.section) for c, _ in retriever.search(question, k=k)]


# --- loader ---
def test_loads_all_ten_policy_files():
    assert len({c.source for c in load_chunks(POLICY_DIR)}) == 10


def test_every_chunk_is_citable():
    for chunk in load_chunks(POLICY_DIR):
        assert chunk.source.endswith(".md")
        assert chunk.section
        assert chunk.text.strip()


# --- retriever ---
def test_normalise_strips_plurals_and_stop_words():
    assert normalise("The taxis claims") == ["taxi", "claim"]


def test_taxi_question_reaches_both_claims_chunks():
    top = top_sections("How do I claim a taxi fare on a business trip?", k=5)
    assert ("04_business_travel_policy.md", "6. Claims") in top
    assert ("05_expense_reimbursement_policy.md", "2. Submitting claims") in top


def test_regression_lost_laptop_chunk_within_top_10():
    # Ranked 8th: the reason the service retrieves k=10, not 5.
    top = top_sections("I lost my work laptop. What should I do?", k=10)
    assert ("06_it_equipment_and_security_policy.md", "2. Loss or theft") in top


def test_regression_hotel_approvals_chunk_within_top_10():
    q = "A hotel costing NGN 70,000 per night on a domestic work trip. Who needs to approve my claim?"
    top = top_sections(q, k=10)
    assert ("05_expense_reimbursement_policy.md", "3. Approvals") in top


# --- QA service ---
CLAIMS_QUOTE = (
    "Travel costs not booked by the Travel Desk (for example taxis) "
    "are claimed under the Expense Reimbursement Policy (FIN-01)."
    )
TAXI_Q = "How do I claim a taxi fare on a business trip?"


def _claims_excerpt_number() -> int:
    hits = Retriever(load_chunks(POLICY_DIR)).search(TAXI_Q, k=10)
    return next(
        i for i, (c, _) in enumerate(hits, start=1)
        if c.source.startswith("04") and c.section == "6. Claims"
    )


def _source_text() -> str:
    return (POLICY_DIR / "04_business_travel_policy.md").read_text(encoding="utf-8")


def test_citation_matches_contract_and_quote_is_verbatim():
    reply = json.dumps({
        "answered": True, "answer": "Claim under FIN-01.",
        "sources": [{"excerpt": _claims_excerpt_number(), "quote": CLAIMS_QUOTE}],
    })
    cite = make_service(FakeLLM(reply)).ask(TAXI_Q).citations[0]
    assert (cite.doc_id, cite.section) == ("04_business_travel_policy", "6")
    assert _clean(cite.quote) in _clean(_source_text())


def test_paraphrased_quote_is_snapped_to_a_real_source_line():
    reply = json.dumps({
        "answered": True, "answer": "Claim under FIN-01.",
        "sources": [{"excerpt": _claims_excerpt_number(),
                     "quote": "taxis are claimed under the expense policy"}],
    })
    cite = make_service(FakeLLM(reply)).ask(TAXI_Q).citations[0]
    assert _clean(cite.quote) in _clean(_source_text())

def test_invented_citation_number_means_no_answer():
    reply = json.dumps({"answered": True, "answer": "made up", "sources": [99]})
    result = make_service(FakeLLM(reply)).ask("How many days of annual leave do I get?")
    assert not result.answered
    assert result.answer == NOT_FOUND
    assert result.citations == []


def test_model_refusal_passes_through_without_citations():
    reply = json.dumps({"answered": False, "answer": "Not covered", "sources": []})
    result = make_service(FakeLLM(reply)).ask("What is the dress code?")
    assert not result.answered
    assert result.citations == []


def test_question_with_no_keyword_overlap_never_calls_llm():
    class MustNotBeCalled:
        def complete(self, system: str, user: str) -> str:
            raise AssertionError("LLM should not be called")

    result = make_service(MustNotBeCalled()).ask("zzzzqqqq xyzzy")
    assert not result.answered


def test_parse_json_tolerates_markdown_fences():
    assert _parse_json('```json\n{"answered": false}\n```') == {"answered": False}


def test_empty_answered_text_is_refused():
    reply = json.dumps({
        "answered": True,
        "answer": "   ",
        "sources": [{"excerpt": 1, "quote": ""}],
    })
    result = make_service(FakeLLM(reply)).ask("How many days of annual leave do I get?")
    assert not result.answered
    assert result.answer == NOT_FOUND
    assert result.citations == []


class FlakyLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, system, user):
        return self.replies.pop(0)


def test_one_malformed_reply_is_retried():
    good = json.dumps({"answered": False, "answer": "x", "sources": []})
    result = make_service(FlakyLLM(["not json at all", good])).ask(
        "How many days of annual leave do I get?"
    )
    assert not result.answered


def test_two_malformed_replies_still_fail():
    with pytest.raises(ValueError):
        make_service(FlakyLLM(["nope", "still nope"])).ask(
            "How many days of annual leave do I get?"
        )