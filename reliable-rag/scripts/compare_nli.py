import argparse
import logging
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from verify.nli_scorer import TransformersNLIScorer


PASSAGE_41 = (
    "4. Attendance and participation "
    "4.1 Minimum attendance A student must attend at least 75 percent of "
    "eligible instructional sessions in each course to be eligible for "
    "the regular end-semester examination in that course. "
    "Attendance is calculated separately for every course. "
    "4.2 Calculation Attendance percentage equals attended eligible "
    "sessions divided by total eligible sessions, multiplied by 100."
)

PASSAGE_B1 = (
    "B.1 Attendance at threshold A student attends 36 of 48 eligible "
    "sessions. The percentage is 36 / 48 x 100 = 75%. "
    "The student meets the numeric threshold in Section 4.1, "
    "assuming the official session count is correct."
)

C001 = (
    "A student must attend at least 75 percent of eligible instructional "
    "sessions in each course."
)
C002 = (
    "A student must attend at least 75 percent of eligible "
    "instructional sessions."
)
C003 = "A student must attend at least 60 percent of eligible instructional sessions in each course."
C004 = "Students receive automatic attendance relaxation."


def parse_args() -> argparse.Namespace:
    """Parse optional model names for the comparison."""

    parser = argparse.ArgumentParser(
        description="Compare whole-passage and sentence-level NLI results."
    )
    parser.add_argument(
        "--small-model",
        default="cross-encoder/nli-deberta-v3-small",
    )
    parser.add_argument(
        "--base-model",
        default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    )
    return parser.parse_args()


def print_row(
    variant: str,
    premise: str,
    claim: str,
    elapsed: float,
    result,
) -> None:
    """Print one comparison table row."""

    key_premise = result.key_premise or "-"
    print(
        f"{variant:<20} "
        f"entailment={result.entailment:.6f} "
        f"neutral={result.neutral:.6f} "
        f"contradiction={result.contradiction:.6f} "
        f"seconds={elapsed:.3f} "
        f"key={key_premise}"
    )
    print(f"  premise={premise[:100]}")
    print(f"  hypothesis={claim}")


def main() -> None:
    """Run and print NLI model comparisons."""

    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    cases = [
        (PASSAGE_41, C001),
        (PASSAGE_B1, C001),
        (PASSAGE_41, C002),
        (PASSAGE_B1, C002),
        (PASSAGE_41, C003),
        (PASSAGE_41, C004),
    ]

    print("| variant | entailment | neutral | contradiction | seconds | key premise |")
    print("|---|---:|---:|---:|---:|---|")

    small = TransformersNLIScorer(
        model_name=args.small_model,
        batch_size=8,
        max_length=512,
    )
    base = TransformersNLIScorer(
        model_name=args.base_model,
        batch_size=8,
        max_length=512,
    )

    for premise, claim in cases:
        started = time.perf_counter()
        try:
            whole = small.score_pairs([(premise, claim)])[0]
            whole_key = premise
        except Exception as error:
            print(
                f"| small whole |  unavailable | unavailable | unavailable | "
                f"- | {error} |"
            )
            continue
        elapsed = time.perf_counter() - started
        print(
            f"| small whole | {whole.entailment:.6f} | {whole.neutral:.6f} | "
            f"{whole.contradiction:.6f} | {elapsed:.3f} | {whole_key[:90].replace('|', '/')} |"
        )

        started = time.perf_counter()
        try:
            small_sentence = small.score_passage(premise, claim)
        except Exception as error:
            print(
                f"| small sentence | unavailable | unavailable | unavailable | "
                f"- | {error} |"
            )
            continue
        elapsed = time.perf_counter() - started
        print(
            f"| small sentence | {small_sentence.entailment:.6f} | "
            f"{small_sentence.neutral:.6f} | "
            f"{small_sentence.contradiction:.6f} | {elapsed:.3f} | "
            f"{(small_sentence.key_premise or '-')[:90].replace('|', '/')} |"
        )

        started = time.perf_counter()
        try:
            base_sentence = base.score_passage(premise, claim)
        except Exception as error:
            print(
                f"| base sentence | unavailable | unavailable | unavailable | "
                f"- | {error} |"
            )
            continue
        elapsed = time.perf_counter() - started
        print(
            f"| base sentence | {base_sentence.entailment:.6f} | "
            f"{base_sentence.neutral:.6f} | "
            f"{base_sentence.contradiction:.6f} | {elapsed:.3f} | "
            f"{(base_sentence.key_premise or '-')[:90].replace('|', '/')} |"
        )


if __name__ == "__main__":
    main()
