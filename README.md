# Grounded or Not?

Check a support answer against a short English policy. Each claim gets a verdict, the matching policy sentence when available, and a reason.

## 1. Quick Start

From the project directory, run the nine examples with Python 3.10+.

```sh
python checker.py --demo
```

The checker runs offline using only the Python standard library. The command prints JSON. In Case 03, for example, the policy supports the shipping price and has no overlap with free tracking, so the answer gets `MIXED`.

| Task | Command |
| --- | --- |
| Run all tests | `python -m unittest -v` |
| Check two UTF-8 files | `python checker.py --reference <file> --answer <file>` |
| Inspect errors on 18 labelled claims | `python evaluate.py` |

Replace each `<file>` with a path. You can also call `check_grounding(reference, answer)` with two strings. To check coverage, add `--require "A valid receipt is required."` once per required policy sentence, copying its exact text. The separate `missing_required` list leaves the verdict unchanged.

## 2. Approach & Design Decisions

**Split conservatively.** Split at sentence boundaries and line breaks. A semicolon or a comma followed by “and”, “but” or “however” splits a compound claim only when each side has at least three words. “A and B” stays intact.

**Find the right sentence.** Rank sentences by Jaccard similarity over normalized subject terms, excluding numbers, currencies and attached units. In Case 07, “Standard shipping costs ₹120” scores **1.0** against standard shipping (₹50) and **0.5** against express shipping (₹120). The matching number cannot steer retrieval.

**Run three checks on the best match.**

| Check | Decision |
| --- | --- |
| Quantity and unit | Group quantities by dimension (`currency`, `duration`, `storage`, `percent`, `weight`, `count`) so multi-figure sentences compare like-for-like (e.g., `$9` vs `$29` without being confused by `5 GB`). Normalize number words (`zero`–`twenty`), simple ranges (`5 to 7 days`, `5-7 days`), and exact clock/week durations (`14 days` = `2 weeks`, `24 hours` = `1 day`, `90 minutes` = `1.5 hours`, `7 calendar days` = `1 week`). Business days, months and years stay distinct. Only flag conflicting prices when subject terms match; an unlisted service with a different price is `UNSUPPORTED`. |
| Polarity | Check whether the answer reverses a permission or requirement, including “without a receipt” when a receipt is required. Common fee-waiver phrases (`complimentary`, `no charge`, `no fee`, `free of charge`, `without a fee`) normalize to `free`, and `free` vs. a non-zero monetary amount on the same subject is `CONTRADICTED`. |
| Scope | Treat “unused” as a requirement in the demo policy. Explicitly removing it gives `CONTRADICTED` (Case 08). Silently omitting it gives `UNSUPPORTED` (Case 09). |

**Separate `OFF_TOPIC` from `UNSUPPORTED`.** When a non-empty policy shares zero subject terms with a claim, the claim is `OFF_TOPIC` (Case 02, Case 06). When subject terms overlap—even weakly, or with ties or omitted conditions—the claim falls back to `UNSUPPORTED`. Support requires at least 0.65 similarity, matched quantities, no new claim terms and no omitted known restrictions. These thresholds are heuristics.

**Combine verdicts.** A unanimous answer gets its claims’ verdict. Any combination of different verdicts gives `MIXED`, including `SUPPORTED` plus `CONTRADICTED`. An empty answer yields zero claims and a `null` verdict. With an empty policy, every claim is `UNSUPPORTED`.

## 3. Example Output

**How often did the checker accept a claim it shouldn't?** I used [18 hand-labelled claims](evaluation.csv) to compare the checker with a baseline that accepts any claim whose best subject overlap reaches 0.65. Both use the same evidence retrieval.

| Method | Correctly accepted among 6 supported claims | Incorrectly accepted among 12 other claims |
| --- | ---: | ---: |
| Similarity alone | 6 | 9 |
| Full checker | 6 | 2 |

The checker gave the correct three-way verdict on **15 of 18 claims** (CSV line 17, *“A courier will phone before arrival.”*, shares no lexical tokens with *“Card delivery takes 4 business days.”*, so it now returns `OFF_TOPIC` instead of `UNSUPPORTED`; before adding `OFF_TOPIC`, the checker scored 16/18). Run `python evaluate.py` to see the confusion matrix and all three disagreements. I selected these cases to probe specific failures, so the results don't estimate accuracy on real customer answers.

The 32 unit tests (30 passing plus 2 `@unittest.expectedFailure` limitation tests) check all nine overall verdicts, all 11 claim verdicts in order, multi-figure dimension matching, `free`/`complimentary` vs. paid amounts, number words, ranges, duration equivalence, `OFF_TOPIC` separation, conflicting conditions, subject confusion, header filtering and silent omissions. This summary comes from `python -m unittest -v` on Python 3.12.3.

```text
----------------------------------------------------------------------
Ran 32 tests in 0.027s

OK (expected failures=2)
```

These four case objects are copied verbatim from `python checker.py --demo`.

<details>
<summary>Case 01 · Supported</summary>

```json
    {
      "id": "01",
      "answer": "Standard shipping costs ₹50. A valid receipt is required.",
      "overall_verdict": "SUPPORTED",
      "total_claims": 2,
      "supported": 2,
      "unsupported": 0,
      "contradicted": 0,
      "off_topic": 0,
      "claims": [
        {
          "claim": "Standard shipping costs ₹50.",
          "verdict": "SUPPORTED",
          "evidence": "Standard shipping costs ₹50.",
          "reason": "The claim matches the cited policy."
        },
        {
          "claim": "A valid receipt is required.",
          "verdict": "SUPPORTED",
          "evidence": "A valid receipt is required.",
          "reason": "The claim matches the cited policy."
        }
      ]
    }
```

</details>

<details>
<summary>Case 03 · Mixed</summary>

```json
    {
      "id": "03",
      "answer": "Standard shipping costs ₹50, and tracking is free.",
      "overall_verdict": "MIXED",
      "total_claims": 2,
      "supported": 1,
      "unsupported": 0,
      "contradicted": 0,
      "off_topic": 1,
      "claims": [
        {
          "claim": "Standard shipping costs ₹50",
          "verdict": "SUPPORTED",
          "evidence": "Standard shipping costs ₹50.",
          "reason": "The claim matches the cited policy."
        },
        {
          "claim": "tracking is free.",
          "verdict": "OFF_TOPIC",
          "evidence": null,
          "reason": "No topic overlap with the policy document."
        }
      ]
    }
```

</details>

<details>
<summary>Case 07 · Subject confusion</summary>

```json
    {
      "id": "07",
      "answer": "Standard shipping costs ₹120.",
      "overall_verdict": "CONTRADICTED",
      "total_claims": 1,
      "supported": 0,
      "unsupported": 0,
      "contradicted": 1,
      "off_topic": 0,
      "claims": [
        {
          "claim": "Standard shipping costs ₹120.",
          "verdict": "CONTRADICTED",
          "evidence": "Standard shipping costs ₹50.",
          "reason": "The policy states 50 INR but the claim states 120 INR."
        }
      ]
    }
```

</details>

<details>
<summary>Case 05 · Contradiction</summary>

```json
    {
      "id": "05",
      "answer": "International orders are eligible for returns.",
      "overall_verdict": "CONTRADICTED",
      "total_claims": 1,
      "supported": 0,
      "unsupported": 0,
      "contradicted": 1,
      "off_topic": 0,
      "claims": [
        {
          "claim": "International orders are eligible for returns.",
          "verdict": "CONTRADICTED",
          "evidence": "International orders are not eligible for returns.",
          "reason": "The claim affirms what the policy explicitly rules out."
        }
      ]
    }
```

</details>

## 4. Limitations & What I Would Change Next

Two probes outside the nine examples produced false positives. Both answers should be `UNSUPPORTED` on the evidence given, and both are pinned as `@unittest.expectedFailure` tests in `test_checker.py`.

| Policy | Answer | Actual result | Why it failed |
| --- | --- | --- | --- |
| The customer pays the supplier. | The supplier pays the customer. | `SUPPORTED` | Both statements contain the same words. The bag of words loses who pays whom. |
| Only sealed boxes qualify. | Only boxes qualify. | `SUPPORTED` | “Only” remains, but “sealed” disappears. The fixed qualifier list misses the change in eligibility. |

**Lexical `OFF_TOPIC` trade-off.** Without embeddings or world knowledge, zero word overlap cannot distinguish an unrelated fact (*“The company was founded in 2015.”*) from a domain-relevant claim using unfamiliar words (*“A courier will phone before arrival.”* on `evaluation.csv` line 17). Both return `OFF_TOPIC`.

**Next change.** Pair a lightweight natural language inference (NLI) model with the existing quantity and negation checks. The model would see the full sentence and claim in order, so it could evaluate roles and conditions in context. I would measure false support on unseen examples of these two failures alongside correct paraphrases.

## 5. How I Used Codex

I iterated on the plan with Codex and asked it to commit the expected verdicts before writing the checker. The checker sees only the policy and answer. A test removes the expected labels and verifies identical demo output.

Codex also tested unrelated policies for visitor ID requirements and postage prices. I chose to fix the different-service price bug and document the two language failures above. Adding a rule for “sealed” would leave the next unfamiliar qualifier unresolved.

For the comparison, I kept the checker fixed, committed the 18 labels first, and used Codex to compare decisions with and without the verification rules.
