"""Check short English support answers against a policy, using the standard library."""

import argparse
import json
import re
from collections import Counter, defaultdict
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
_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_UNIT = (
    r"%|(?:business days?|calendar days?|days?|hours?|minutes?|"
    r"weeks?|months?|years?|rupees?|inr|usd|eur|gbp|kg|gb|mb|tb)\b"
)
QUANTITY = re.compile(
    rf"(?<!\w)(?:(?P<currency>[₹$€£]|inr|rs\.?|usd|eur|gbp)\s*)?(?P<value>{_NUM})"
    rf"(?:\s*(?:to|[-–])\s*(?:(?P<currency2>[₹$€£]|inr|rs\.?|usd|eur|gbp)\s*)?(?P<end>{_NUM}))?"
    rf"(?:\s*(?P<unit>{_UNIT}))?"
)
NUMBER_WORDS = {
    w: str(i) for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
NUMBER_WORD = re.compile(r"(?<!\bno )(?<!\bevery )(?<!\bany )\b(" + "|".join(NUMBER_WORDS) + r")\b(?!-time\b)")
STORAGE_UNITS = {"gb", "mb", "tb"}

UNIT_ALIASES = {
    "business days": "business day", "months": "month", "years": "year",
}
TIME_MINUTES = {
    "minute": 1, "minutes": 1, "hour": 60, "hours": 60, "day": 1440,
    "days": 1440, "calendar day": 1440, "calendar days": 1440,
    "week": 10080, "weeks": 10080,
}
STOP = set("a an the is are was were be been of for to on in at by from with and or you your we there".split())
ALIASES = {
    "products": "product", "items": "product", "item": "product",
    "returns": "return", "returned": "return", "orders": "order",
    "refunds": "refund", "costs": "cost", "receipts": "receipt",
    "permitted": "allowed", "must": "required", "may": "can", "qualifies": "qualify",
    "need": "required", "needs": "required", "require": "required", "requires": "required",
    "complimentary": "free",
}
NEGATIVE = {"not", "no", "never", "cannot", "without"}
RESTRICTIONS = {"unused", "valid", "only", "required"}
UNIVERSAL = {"all", "every", "everyone", "anyone", "any", "regardless", "always"}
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
    text = re.sub(
        r"\b(?:no (?:fee|charge)s?|free of charge|without (?:a )?(?:fee|charge)s?)\b",
        "free", text,
    )
    return NUMBER_WORD.sub(lambda m: NUMBER_WORDS[m[0]], text)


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


def quantities(text: str) -> list[tuple[Decimal, Decimal, str]]:
    """Keep (low, high, unit) triples; exact clock/week durations map to minutes."""
    items = []
    for match in QUANTITY.finditer(normalize_text(text)):
        low = Decimal(match["value"].replace(",", ""))
        high = Decimal(match["end"].replace(",", "")) if match["end"] else low
        unit = (match["currency"] or match["currency2"] or match["unit"] or "").rstrip(".")
        if unit in TIME_MINUTES:
            scale = TIME_MINUTES[unit]
            items.append((low * scale, high * scale, "minute"))
        else:
            unit = CURRENCIES.get(unit, UNIT_ALIASES.get(unit, unit))
            items.append((low, high, unit))
    return items


def _dimension(unit: str) -> str:
    if unit in CURRENCIES.values(): return "currency"
    if unit == "minute" or unit in ("business day", "month", "year"): return "duration"
    if unit in STORAGE_UNITS: return "storage"
    if unit == "%": return "percent"
    return "weight" if unit == "kg" else "count"


def _group_quantities(items: list[tuple[Decimal, Decimal, str]]) -> dict[str, list]:
    grouped: dict[str, list] = defaultdict(list)
    for item in items:
        grouped[_dimension(item[2])].append(item)
    return grouped


def _compatible(claim_q: tuple[Decimal, Decimal, str], policy_q: tuple[Decimal, Decimal, str]) -> bool:
    low, high, unit = claim_q
    target_low, target_high, target_unit = policy_q
    return not (unit and target_unit and unit != target_unit) and target_low <= low and high <= target_high


def _format_quantity(low: Decimal, high: Decimal, unit: str) -> str:
    if unit == "minute":
        for size, label in ((1440, "day"), (60, "hour"), (1, "minute")):
            if low % size == 0 and high % size == 0:
                lo, hi = int(low // size), int(high // size)
                return f"{lo} to {hi} {label}s" if lo != hi else f"{lo} {label}{'' if lo == 1 else 's'}"
        unit = "minutes"
    lo, hi = format(low.normalize(), "f"), format(high.normalize(), "f")
    if unit in ("business day", "month", "year") and (low != high or low != 1):
        unit = f"{unit}s"
    return f"{lo} to {hi} {unit}".strip() if low != high else f"{lo} {unit}".strip()


def detect_contradiction(claim: str, evidence: str) -> str | None:
    """Explain an explicit conflict with one relevant sentence, if present."""
    stated, policy_words = words(claim), words(evidence)
    claim_topic, policy_topic = stated - IGNORE_FOR_RANKING, policy_words - IGNORE_FOR_RANKING
    same_topic = claim_topic == policy_topic
    given_groups, expected_groups = _group_quantities(quantities(claim)), _group_quantities(quantities(evidence))
    subset_multi = (len(expected_groups) > len(given_groups) and claim_topic <= policy_topic
                    and not ((policy_words - stated) & RESTRICTIONS))
    for dim, given in given_groups.items():
        expected = expected_groups.get(dim)
        if not expected or len(given) != len(expected):
            continue
        if dim == "currency" and not (same_topic or subset_multi):
            continue
        for claim_q, policy_q in zip(given, expected):
            if not _compatible(claim_q, policy_q):
                return f"The policy states {_format_quantity(*policy_q)} but the claim states {_format_quantity(*claim_q)}."

    price_topic = (claim_topic - {"free", "cost"}) == (policy_topic - {"free", "cost"})
    if price_topic:
        claim_free = "free" in stated and not (stated & NEGATIVE)
        policy_free = "free" in policy_words and not (policy_words & NEGATIVE)
        claim_paid = next((q for q in given_groups.get("currency", ()) if q[1] > 0), None)
        policy_paid = next((q for q in expected_groups.get("currency", ()) if q[1] > 0), None)
        if claim_free and policy_paid:
            return f"The policy states {_format_quantity(*policy_paid)} but the claim states free."
        if policy_free and claim_paid:
            return f"The policy states free but the claim states {_format_quantity(*claim_paid)}."

    if bool(stated & NEGATIVE) != bool(policy_words & NEGATIVE):
        if "without" in stated and "required" in policy_words:
            return "The claim waives a requirement in the policy."
        if policy_words & NEGATIVE:
            return "The claim affirms what the policy explicitly rules out."
        return "The claim denies what the policy explicitly allows."

    removed = (policy_words - stated) & RESTRICTIONS
    waives_req = bool(stated & {"without", "optional", "no", "not", "waived", "regardless"})
    if removed and ((removed - {"required"} and stated & UNIVERSAL)
                    or ("required" in removed and waives_req)):
        return f"The claim explicitly removes the condition {min(removed)!r}."
    return None


def verify_claim(claim: str, evidence: list[tuple[str, float]], has_policy: bool = True) -> dict:
    """Use the stored relevance score, then verify against just the best sentence."""
    result = {"claim": claim, "verdict": "UNSUPPORTED", "evidence": None}
    if not evidence:
        if has_policy:
            return {**result, "verdict": "OFF_TOPIC",
                    "reason": "No topic overlap with the policy document."}
        return {**result, "reason": "No relevant policy sentence found."}
    if evidence[0][1] < MIN_RELEVANCE:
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
    given_groups, expected_groups = _group_quantities(quantities(claim)), _group_quantities(quantities(best))
    dims_ok = bool(given_groups) and all(
        dim in expected_groups and len(items) == len(expected_groups[dim])
        and all(_compatible(c, p) for c, p in zip(items, expected_groups[dim]))
        for dim, items in given_groups.items()
    )
    multi_subset = len(expected_groups) > len(given_groups) and dims_ok and score >= 0.5
    if not (dims_ok if multi_subset else (
        given_groups.keys() == expected_groups.keys() and (not given_groups or dims_ok)
    )):
        return {**result, "reason": "The policy does not establish this amount for this subject."}
    if (score < MIN_SUPPORT and not multi_subset) or stated - policy_words:
        return {**result, "reason": "The policy does not establish the full claim."}
    return {**result, "verdict": "SUPPORTED", "reason": "The claim matches the cited policy."}


def check_grounding(reference: str, answer: str, required_facts: Iterable[str] = ()) -> dict:
    """Any two distinct verdicts give MIXED, including SUPPORTED + CONTRADICTED."""
    policy = sentences(reference)
    punctuated = [s for s in policy if re.search(r'[.!?]["\')\]]*$', s)]
    if punctuated:
        policy = punctuated
    claims = [verify_claim(c, retrieve_evidence(c, policy), bool(policy))
              for c in extract_claims(answer)]
    counts = Counter(c["verdict"] for c in claims)
    report = {
        "overall_verdict": "MIXED" if len(counts) > 1 else next(iter(counts), None),
        "total_claims": len(claims),
        "supported": counts["SUPPORTED"],
        "unsupported": counts["UNSUPPORTED"],
        "contradicted": counts["CONTRADICTED"],
        "off_topic": counts["OFF_TOPIC"],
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
