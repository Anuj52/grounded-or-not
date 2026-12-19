"""Check short English support answers against a policy, using the standard library."""

import re
from decimal import Decimal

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
    "permitted": "allowed", "must": "required", "may": "can",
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
    return [s.strip() for s in SENTENCE.split(text) if s.strip() and WORD.search(s)]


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
