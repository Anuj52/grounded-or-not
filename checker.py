"""Check short English support answers against a policy, using the standard library."""

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path

SENTENCE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
JOIN = re.compile(r",\s+(?:and|but|however)\s+|;\s+", re.I)
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
CURRENCIES = {
    "₹": "INR", "inr": "INR", "rs": "INR", "rupees": "INR", "rupee": "INR",
    "$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP",
}
QUANTITY = re.compile(
    r"(?<!\w)(?:(?P<currency>[₹$€£]|inr|rs\.?|usd|eur|gbp)\s*)?"
    r"(?P<value>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:\s*(?P<unit>%|(?:business days?|calendar days?|days?|hours?|minutes?|"
    r"weeks?|months?|years?|rupees?|inr|usd|eur|gbp|kg|gb)\b))?"
)

STOP = set("a an the is are was were be been of for to on in at by from you your we".split())
ALIASES = {
    "products": "product", "items": "product", "item": "product",
    "returns": "return", "returned": "return", "orders": "order",
    "refunds": "refund", "costs": "cost", "receipts": "receipt",
    "permitted": "allowed", "must": "required", "may": "can", "qualifies": "qualify",
}
NEGATIVE = {"not", "no", "never", "cannot", "without"}
RESTRICTIONS = {"unused", "valid", "only", "required"}
UNIVERSAL = {"all", "every", "everyone", "any", "regardless", "always"}
# These words affect verification, but are weak indicators of the subject.
IGNORE_FOR_RANKING = NEGATIVE | RESTRICTIONS | UNIVERSAL | {"can", "within"}
MIN_RELEVANCE = 0.25
MIN_SUPPORT = 0.65


def normalize_text(text: str) -> str:
    text = " ".join(text.casefold().replace("’", "'").split())
    text = text.replace("can't", "cannot").replace("n't", " not")
    for word, phrase in (("ineligible", "not eligible"), ("unavailable", "not available"),
                         ("prohibited", "not allowed")):
        text = re.sub(rf"\b{word}\b", phrase, text)
    return text


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE.split(text) if re.search(r"\w", s)]


def extract_claims(answer: str) -> list[str]:
    """Keep the source wording and leave short phrases and bare 'and' intact."""
    claims = []
    for sentence in sentences(answer):
        start = 0
        for match in JOIN.finditer(sentence):
            left = sentence[start:match.start()].strip()
            right = sentence[match.end():]
            if len(left.split()) >= 3 and len(right.split()) >= 3:
                claims.append(left)
                start = match.end()
        claims.append(sentence[start:].strip())
    return claims


def words(text: str) -> set[str]:
    # Remove the entire quantity so a matching price or unit cannot win retrieval.
    rest = QUANTITY.sub(" ", normalize_text(text))
    return {ALIASES.get(w, w) for w in WORD.findall(rest)} - STOP - CURRENCIES.keys()


def retrieve_evidence(claim: str, sentences: list[str]) -> list[tuple[str, float]]:
    """Rank by subject overlap. Each score stays with its original policy sentence."""
    query = words(claim) - IGNORE_FOR_RANKING
    ranked = []
    for sentence in sentences:
        topic = words(sentence) - IGNORE_FOR_RANKING
        if query & topic:
            score = len(query & topic) / len(query | topic)
            ranked.append((sentence, score))
    return sorted(ranked, key=lambda pair: pair[1], reverse=True)


def quantities(text: str) -> list[tuple[Decimal, str]]:
    """Keep values with their units, in order. Business days are a separate unit."""
    pairs = []
    for match in QUANTITY.finditer(normalize_text(text)):
        value = Decimal(match["value"].replace(",", ""))
        unit = (match["currency"] or match["unit"] or "").rstrip(".")
        pairs.append((value, CURRENCIES.get(unit, unit)))
    return pairs


def detect_contradiction(claim: str, evidence: str) -> str | None:
    """Explain an explicit conflict with one relevant sentence, if present."""
    stated, policy_words = words(claim), words(evidence)
    same_topic = (stated - IGNORE_FOR_RANKING) == (policy_words - IGNORE_FOR_RANKING)
    given, expected = quantities(claim), quantities(evidence)
    if len(given) == len(expected):
        for (value, unit), (target, target_unit) in zip(given, expected):
            # Compare prices only for the same service.
            is_price = unit in CURRENCIES.values() or target_unit in CURRENCIES.values()
            if is_price and not same_topic:
                continue
            if value != target or (unit and target_unit and unit != target_unit):
                actual = f"{value} {unit}".strip()
                policy = f"{target} {target_unit}".strip()
                return f"The policy states {policy} but the claim states {actual}."

    if bool(stated & NEGATIVE) != bool(policy_words & NEGATIVE):
        if "without" in stated and "required" in policy_words:
            return "The claim waives a requirement in the policy."
        if policy_words & NEGATIVE:
            return "The claim affirms what the policy explicitly rules out."
        return "The claim denies what the policy explicitly allows."

    removed = (policy_words - stated) & RESTRICTIONS
    if removed and stated & UNIVERSAL:
        return f"The claim explicitly removes the condition {min(removed)!r}."
    return None


def verify_claim(claim: str, evidence: list[tuple[str, float]]) -> dict:
    """Use the stored relevance score, then verify against just the best sentence."""
    result = {"claim": claim, "verdict": "UNSUPPORTED", "evidence": None}
    if not evidence or evidence[0][1] < MIN_RELEVANCE:
        return {**result, "reason": "No relevant policy sentence found."}

    best, score = evidence[0]
    if any(s == score and text != best for text, s in evidence[1:]):
        return {**result, "reason": "Several policy sentences match equally well."}

    result["evidence"] = best
    conflict = detect_contradiction(claim, best)
    if conflict:
        return {**result, "verdict": "CONTRADICTED", "reason": conflict}

    # A close textual match can still omit an eligibility condition.
    stated, policy_words = words(claim), words(best)
    missing = (policy_words - stated) & RESTRICTIONS
    if missing:
        return {**result, "reason": f"Omits required condition {min(missing)!r}."}
    if quantities(claim) != quantities(best):
        return {**result, "reason": "The policy does not establish this amount for this subject."}
    if score < MIN_SUPPORT or stated - policy_words:
        return {**result, "reason": "The policy does not establish the full claim."}
    return {**result, "verdict": "SUPPORTED", "reason": "The claim matches the cited policy."}


def check_grounding(reference: str, answer: str, required_facts: Iterable[str] = ()) -> dict:
    """Any two distinct verdicts give MIXED, including SUPPORTED + CONTRADICTED."""
    policy = sentences(reference)
    claims = [verify_claim(c, retrieve_evidence(c, policy)) for c in extract_claims(answer)]
    counts = Counter(c["verdict"] for c in claims)
    report = {
        "overall_verdict": "MIXED" if len(counts) > 1 else next(iter(counts), None),
        "total_claims": len(claims),
        "supported": counts["SUPPORTED"],
        "unsupported": counts["UNSUPPORTED"],
        "contradicted": counts["CONTRADICTED"],
        "claims": claims,
    }
    required = list(required_facts)
    if required:
        if not set(required).issubset(policy):
            raise ValueError("Each required fact must be an exact policy sentence.")
        covered = {c["evidence"] for c in claims if c["verdict"] == "SUPPORTED"}
        report["missing_required"] = [fact for fact in required if fact not in covered]
    return report


def demo() -> dict:
    """Run the example inputs without consulting their expected results."""
    source = Path(__file__).with_name("examples.json")
    examples = json.loads(source.read_text(encoding="utf-8"))
    reference = examples["reference"]
    cases = []
    for case in examples["cases"]:
        report = check_grounding(reference, case["answer"])
        cases.append({"id": case["id"], "answer": case["answer"], **report})
    return {"reference": reference, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Run the examples and print JSON")
    mode.add_argument("--reference", type=Path, help="UTF-8 policy file")
    parser.add_argument("--answer", type=Path, help="UTF-8 answer file")
    parser.add_argument("--require", action="append", default=[], metavar="SENTENCE",
                        help="Flag an omitted policy sentence (repeatable)")
    args = parser.parse_args()
    try:
        if args.demo:
            if args.answer or args.require:
                parser.error("--demo cannot be combined with --answer or --require")
            report = demo()
        else:
            if not args.answer:
                parser.error("--reference requires --answer")
            report = check_grounding(
                args.reference.read_text(encoding="utf-8-sig"),
                args.answer.read_text(encoding="utf-8-sig"),
                args.require,
            )
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
