import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.llm import OllamaClient
from verify.claim_decomposer import ClaimDecomposer


def parse_args() -> argparse.Namespace:
    """Parse the command-line answer argument."""

    parser = argparse.ArgumentParser(
        description="Split an answer into atomic claims."
    )
    parser.add_argument("answer", help="Answer text to decompose")
    return parser.parse_args()


def main() -> None:
    """Run claim decomposition and print each claim."""

    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    result = ClaimDecomposer(OllamaClient()).decompose(args.answer)

    print(f"method={result.method}")
    for warning in result.warnings:
        print(f"warning={warning}")
    for claim in result.claims:
        print(f"{claim.claim_id}: {claim.text}")


if __name__ == "__main__":
    main()