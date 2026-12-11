import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/ask")
POLICY_DIR = Path("data/policies")
REFERENCE_FILES = [Path("eval/questions.json"), Path("eval/questions_extra.json")]
FIELDS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]

# Built-in references for the 15 official questions. They are kept here so the
# evaluator does not depend on deleted or optional reference JSON files.
OFFICIAL_REFERENCES = {
    "How many days of annual leave do I get after my probation ends?": {
        "should_refuse": False,
        "expected_sources": ["01_annual_leave_policy"],
    },
    "How many unused leave days can I carry over into next year, and when do I have to use them?": {
        "should_refuse": False,
        "expected_sources": ["01_annual_leave_policy"],
    },
    "When do I need a medical certificate for sick leave?": {
        "should_refuse": False,
        "expected_sources": ["02_sick_leave_policy"],
    },
    "Which days am I expected to be in the office?": {
        "should_refuse": False,
        "expected_sources": ["03_remote_and_hybrid_work_policy"],
    },
    "How far in advance do I need to request an international trip?": {
        "should_refuse": False,
        "expected_sources": ["04_business_travel_policy"],
    },
    "What is the deadline for submitting an expense claim?": {
        "should_refuse": False,
        "expected_sources": ["05_expense_reimbursement_policy"],
    },
    "I lost my work laptop. What should I do?": {
        "should_refuse": False,
        "expected_sources": ["06_it_equipment_and_security_policy"],
    },
    "What is my yearly budget for training and courses?": {
        "should_refuse": False,
        "expected_sources": ["07_learning_and_development_policy"],
    },
    "How much paternity leave do I get?": {
        "should_refuse": False,
        "expected_sources": ["08_parental_leave_policy"],
    },
    "A supplier sent me a gift worth NGN 25,000. Can I keep it?": {
        "should_refuse": False,
        "expected_sources": ["09_code_of_conduct_gifts_policy"],
    },
    "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?": {
        "should_refuse": False,
        "expected_sources": ["04_business_travel_policy", "05_expense_reimbursement_policy"],
    },
    "The company paid NGN 300,000 for my certification. If I resign 8 months after finishing it, what do I owe, and what happens to my unused annual leave?": {
        "should_refuse": False,
        "expected_sources": ["07_learning_and_development_policy", "01_annual_leave_policy"],
    },
    "What percentage of my salary does the company contribute to my pension?": {
        "should_refuse": True,
        "expected_sources": [],
    },
    "Can I bring my dog to the office?": {
        "should_refuse": True,
        "expected_sources": [],
    },
    "What is the vesting schedule for employee stock options?": {
        "should_refuse": True,
        "expected_sources": [],
    },
}


def load_reference() -> dict[str, dict]:
    """Load optional JSON references, then add the 15 built-in official references."""
    ref: dict[str, dict] = dict(OFFICIAL_REFERENCES)
    for path in REFERENCE_FILES:
        if path.exists():
            for item in json.loads(path.read_text(encoding="utf-8")):
                ref[item["question"].strip()] = item
    return ref


def load_questions(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        items = json.loads(path.read_text(encoding="utf-8"))
        return [{"id": str(q["id"]), "question": q["question"].strip()} for q in items]
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    questions = []
    for row in rows:
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        if "id" not in row or "question" not in row:
            sys.exit(f"CSV needs 'id' and 'question' columns; found: {list(row)}")
        questions.append({"id": row["id"], "question": row["question"]})
    return questions


def ask(question: str) -> dict:
    req = urllib.request.Request(
        API_URL,
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def _clean(text: str) -> str:
    """Ignore markdown symbols and extra spaces, like the grader's check."""
    return re.sub(r"\s+", " ", re.sub(r"[*#`\-]", "", text)).strip()


def quote_ok(doc_id: str, quote: str) -> bool:
    path = POLICY_DIR / f"{doc_id}.md"
    if not path.exists() or not quote.strip():
        return False
    return _clean(quote) in _clean(path.read_text(encoding="utf-8"))


def draft_outcome(ref: dict | None, result: dict | None) -> tuple[str, str]:
    if result is None:
        return "incorrect", "Request failed or timed out; see server log."
    if ref is None:
        return "", "No reference answer on file: grade by hand."
    if ref.get("should_refuse"):
        if not result["answered"]:
            return "correct_refusal", ""
        return "missed_refusal", "Answered although the documents do not contain the answer."
    if not result["answered"]:
        return "wrong_refusal", "Refused although the answer is in the documents."

    notes = []
    bad = [c for c in result["citations"] if not quote_ok(c["doc_id"], c["quote"])]
    if bad:
        notes.append("Quote not found verbatim in source: " + ", ".join(c["doc_id"] for c in bad))
    expected = {s.removesuffix(".md") for s in ref.get("expected_sources", [])}
    cited = {c["doc_id"] for c in result["citations"]}
    if expected and not expected <= cited:
        notes.append("Missing expected document(s): " + ", ".join(sorted(expected - cited)))
    if notes:
        return "partially_correct", "DRAFT: " + " ".join(notes)
    return "correct", ""


def main() -> None:
    questions_path = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/test_questions.csv")
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "eval/results.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reference = load_reference()

    rows = []
    for q in load_questions(questions_path):
        start = time.time()
        try:
            result = ask(q["question"])
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"[{q['id']}] request failed: {exc}")
            result = None
        elapsed = time.time() - start

        outcome, notes = draft_outcome(reference.get(q["question"]), result)
        citations = ";".join(dict.fromkeys(f"{c['doc_id']}#{c['section']}" for c in result["citations"])) if result else ""
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "answered": str(result["answered"]).lower() if result else "",
            "answer": result["answer"] if result else "",
            "citations": citations,
            "outcome": outcome,
            "notes": notes,
        })
        slow = "  (SLOW: contract limit is 60s)" if elapsed > 45 else ""
        print(f"\n[{q['id']}] {q['question']}\n  outcome: {outcome or 'GRADE BY HAND'}  ({elapsed:.1f}s){slow}")
        if result:
            print(f"  answer: {result['answer']}\n  cited:  {citations or '-'}")
        if notes:
            print(f"  notes:  {notes}")

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== SUMMARY (draft outcomes) ===")
    for outcome, count in Counter(r["outcome"] or "ungraded" for r in rows).most_common():
        print(f"{outcome:20} {count}")
    print(f"\nSaved {out_path}. Read every row yourself before submitting.")


if __name__ == "__main__":
    main()