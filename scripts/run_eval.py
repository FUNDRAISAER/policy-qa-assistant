import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

API_URL = "http://127.0.0.1:8000/ask"


def ask(question: str) -> dict:
    req = urllib.request.Request(
        API_URL,
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def classify(item: dict, result: dict | None) -> str:
    if result is None:
        return "error"
    if item.get("should_refuse"):
        return "wrongly_answered" if result["answered"] else "correct_refusal"
    if not result["answered"]:
        return "wrongly_refused"
    expected = set(item.get("expected_sources", []))
    cited = {c["source"] for c in result["citations"]}
    if expected and not expected <= cited:
        return "answered_wrong_source"
    return "answered_source_ok"  # still read the answer text to confirm it is correct


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/questions.json")
    questions = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in questions:
        try:
            result = ask(item["question"])
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"[{item['id']}] request failed: {exc}")
            result = None
        verdict = classify(item, result)
        rows.append({**item, "verdict": verdict, "result": result})
        print(f"\n[{item['id']}] {item['question']}\n  -> {verdict}")
        if result:
            print(f"  answer: {result['answer']}")
            print(f"  cited:  {[c['source'] + ' > ' + c['section'] for c in result['citations']]}")

    print("\n=== SUMMARY ===")
    for verdict, count in Counter(r["verdict"] for r in rows).most_common():
        print(f"{verdict:24} {count}")

    out = Path("eval/results.json")
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved details to {out}")


if __name__ == "__main__":
    main()