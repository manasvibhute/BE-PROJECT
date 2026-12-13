import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from api.main import app
from fastapi.testclient import TestClient
from verify.config import EvidenceSettings
from verify.labeller import label_claim
from verify.schemas import EvidenceItem


def main() -> None:
    """Run starter evaluation cases through /verify/text and print a table."""

    cases_path = PROJECT_ROOT / "eval" / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    labels = ["SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "UNCERTAIN"]
    matrix = {
        expected: {predicted: 0 for predicted in labels}
        for expected in labels
    }
    matches = 0

    print(
        "id | expected | predicted | flag_uncertain | trust_support | reliability | "
        "best_entailment | max_contradiction | claim_count"
    )
    with TestClient(app) as client:
        for case in cases:
            response = client.post(
                "/verify/text",
                json={"answer": case["statement"]},
            )
            if response.status_code != 200:
                print(
                    f"{case['id']} | {case['expected_label']} | "
                    f"ERROR | - | - | - | -"
                )
                continue
            report = response.json()
            claims = report.get("claims", [])
            if len(claims) == 1:
                claim = claims[0]
                verdict = claim.get("verdict") or {}
                predicted = verdict.get("label", "UNCERTAIN")
                reliability = verdict.get("reliability_score")
                evidence_items = claim.get("evidence") or []
                try:
                    evidence_models = [
                        EvidenceItem.model_validate(item)
                        for item in evidence_items
                    ]
                    flag_verdict = label_claim(
                        claim["text"],
                        evidence_models,
                        EvidenceSettings(label_conflict_policy="flag_uncertain"),
                    )
                    trust_verdict = label_claim(
                        claim["text"],
                        evidence_models,
                        EvidenceSettings(label_conflict_policy="trust_support"),
                    )
                    flag_label = flag_verdict.label.value
                    trust_label = trust_verdict.label.value
                except Exception:
                    flag_label = predicted
                    trust_label = predicted
                nli_values = [
                    item.get("nli")
                    for item in evidence_items
                    if item.get("nli") is not None
                ]
                best_entailment = (
                    max(item["entailment"] for item in nli_values)
                    if nli_values
                    else None
                )
                max_contradiction = (
                    max(item["contradiction"] for item in nli_values)
                    if nli_values
                    else None
                )
            else:
                predicted = "UNCERTAIN"
                reliability = None
                best_entailment = None
                max_contradiction = None
                flag_label = "UNCERTAIN"
                trust_label = "UNCERTAIN"
            expected = case["expected_label"]
            if predicted not in labels:
                predicted = "UNCERTAIN"
            matrix[expected][predicted] += 1
            if predicted == expected:
                matches += 1

            def fmt(value):
                return "-" if value is None else f"{value:.3f}"

            print(
                f"{case['id']} | {expected} | {predicted} | "
                f"{flag_label} | {trust_label} | "
                f"{fmt(reliability)} | {fmt(best_entailment)} | "
                f"{fmt(max_contradiction)} | {len(claims)}"
                + (" *claim-count" if len(claims) != 1 else "")
            )

    print(f"\nMatches: {matches}/{len(cases)}")
    print("Confusion matrix:")
    print("expected\\predicted", " ".join(labels))
    for expected in labels:
        print(
            expected,
            " ".join(str(matrix[expected][predicted]) for predicted in labels),
        )


if __name__ == "__main__":
    main()
