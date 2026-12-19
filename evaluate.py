"""Compare the frozen checker with accepting on lexical similarity alone."""

import csv
from collections import Counter
from pathlib import Path

from checker import MIN_SUPPORT, check_grounding, retrieve_evidence, sentences

LABELS = ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")
PRED_LABELS = LABELS + ("OFF_TOPIC",)


def evaluate(cases):
    counts = Counter()
    accepted = Counter()
    misses = []
    for line, row in enumerate(cases, start=2):
        policy, claim, gold = row["reference"], row["claim"], row["expected"]
        if gold not in LABELS:
            raise ValueError(f"Unknown expected verdict on CSV line {line}")
        result = check_grounding(policy, claim)
        if result["total_claims"] != 1:
            raise ValueError(f"Expected one claim on CSV line {line}")
        actual = result["claims"][0]["verdict"]
        counts[gold, actual] += 1
        if actual != gold:
            misses.append((line, claim, gold, actual))

        # Same retrieval and threshold, with verification turned off.
        ranked = retrieve_evidence(claim, sentences(policy))
        if ranked and ranked[0][1] >= MIN_SUPPORT:
            accepted["Similarity only", gold == "SUPPORTED"] += 1
        if actual == "SUPPORTED":
            accepted["Full checker", gold == "SUPPORTED"] += 1

    print("Expected vs predicted (one claim per row)")
    print(f"{'Expected':<16}" + "".join(f"{label:>15}" for label in PRED_LABELS))
    for gold in LABELS:
        print(f"{gold:<16}" + "".join(f"{counts[gold, pred]:>15}" for pred in PRED_LABELS))
    correct = sum(counts[label, label] for label in LABELS)
    positives = sum(counts["SUPPORTED", label] for label in LABELS)
    print(f"\nCorrect three-way verdicts  {correct}/{counts.total()}")
    print(f"\n{'Method':<20}{'False supports':>16}{'True supports':>16}")
    for method in ("Similarity only", "Full checker"):
        false_count = f"{accepted[method, False]}/{counts.total() - positives}"
        true_count = f"{accepted[method, True]}/{positives}"
        print(f"{method:<20}{false_count:>16}{true_count:>16}")
    if misses:
        print("\nDisagreements")
        for line, claim, gold, actual in misses:
            print(f"CSV line {line}  {claim}  Expected {gold}, got {actual}")


if __name__ == "__main__":
    with Path(__file__).with_name("evaluation.csv").open(encoding="utf-8", newline="") as data:
        evaluate(csv.DictReader(data))
