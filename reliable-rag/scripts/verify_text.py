import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from api.main import app
from fastapi.testclient import TestClient


def parse_args() -> argparse.Namespace:
    """Parse the statement to verify."""

    parser = argparse.ArgumentParser(
        description="Decompose and label a statement without LLM generation."
    )
    parser.add_argument("answer", help="Statement text to verify")
    return parser.parse_args()


def main() -> None:
    """Call the text verification endpoint and print readable results."""

    args = parse_args()
    with TestClient(app) as client:
        response = client.post(
            "/verify/text",
            json={"answer": args.answer},
        )
        if response.status_code != 200:
            print(f"error={response.status_code} {response.text}")
            return
        report = response.json()
    for claim in report["claims"]:
        verdict = claim.get("verdict")
        if verdict is None:
            print(claim["claim_id"], claim["text"], "no label")
            continue
        print(
            claim["claim_id"],
            verdict["label"],
            f"reliability={verdict['reliability_score']:.3f}",
        )
        for reason in verdict["reasons"]:
            print(f"  reason: {reason}")
        if verdict["source"]:
            print(
                f"  source: {verdict['source']['doc_name']}, "
                f"page {verdict['source']['page_number']}"
            )


if __name__ == "__main__":
    main()
