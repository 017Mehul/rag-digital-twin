"""Score captured query API payloads without calling a provider."""
import argparse
import json
from pathlib import Path


def evaluate(cases, recorded):
    rows = []
    for case in cases:
        expected = case["expected"]
        response = recorded.get(case["id"])
        status = response.get("answer_status") if response else "missing"
        source_present = False
        expected_terms_present = False
        if expected and response:
            source_present = any(
                item.get("source_file") == expected["source"]
                for item in response.get("evidence", [])
            )
            answer = response.get("response_text", "").casefold()
            expected_terms_present = all(term.casefold() in answer for term in expected["answer_contains"])
        rows.append({
            "id": case["id"],
            "expected": "cited" if expected else "insufficient_evidence",
            "actual": status,
            "source_match": source_present if expected else None,
            "answer_terms_match": expected_terms_present if expected else None,
            "passed": (status == "cited" and source_present and expected_terms_present)
                      if expected else status == "insufficient_evidence",
        })
    return {"passed": sum(row["passed"] for row in rows), "total": len(rows), "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path, help="JSON object keyed by case ID with /api/query response bodies")
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    captured = json.loads(args.responses.read_text(encoding="utf-8"))
    report = evaluate(cases, captured)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] == report["total"] else 1)
