"""Regression tests for the public API and the example inputs."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from checker import (
    check_grounding, demo, detect_contradiction, extract_claims,
    retrieve_evidence, sentences, verify_claim,
)

DATA = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
REFERENCE = DATA["reference"]
CASES = {case["id"]: case for case in DATA["cases"]}


class CheckerTests(unittest.TestCase):
    def test_all_nine_examples_and_ordered_claims(self):
        self.assertEqual(list(CASES), [f"{n:02}" for n in range(1, 10)])
        for case in DATA["cases"]:
            with self.subTest(case=case["id"]):
                self.assertEqual(set(case), {"id", "answer", "expected", "overall"})
                result = check_grounding(REFERENCE, case["answer"])
                claims = result["claims"]
                self.assertEqual(result["overall_verdict"], case["overall"])
                self.assertEqual([c["verdict"] for c in claims], case["expected"])
                self.assertEqual(result["total_claims"], len(case["expected"]))
                for label in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "OFF_TOPIC"):
                    self.assertEqual(result[label.lower()], case["expected"].count(label))
                for c in claims:
                    self.assertTrue(c["reason"].strip())
                    if c["verdict"] not in ("UNSUPPORTED", "OFF_TOPIC"):
                        self.assertIn(c["evidence"], sentences(REFERENCE))

    def test_demo_works_without_expected_labels(self):
        inputs = [{"id": c["id"], "answer": c["answer"]} for c in CASES.values()]
        unlabelled = json.dumps({"reference": REFERENCE, "cases": inputs})
        baseline = demo()
        with patch.object(Path, "read_text", return_value=unlabelled):
            self.assertEqual(demo(), baseline)

    def test_compound_splits_at_three_words_per_side(self):
        for separator in (", and ", ", but ", ", however ", "; "):
            with self.subTest(separator=separator):
                parts = ["Parking is free", "breakfast costs $5."]
                self.assertEqual(extract_claims(separator.join(parts)), parts)

    def test_noun_phrases_and_short_clauses_stay_intact(self):
        for text in ("A and B", "Bring A and B to reception.",
                     "Entry costs $5, and parking too.",
                     "Entry only, and parking costs $5.",
                     "Parking is free and breakfast costs $5."):
            with self.subTest(text=text):
                self.assertEqual(extract_claims(text), [text])

    def test_currency_and_time_units(self):
        for policy, answer in (
            ("A pass costs ₹50.", "A pass costs $50."),
            ("Approval takes 7 business days.", "Approval takes 7 hours."),
            ("Approval takes 7 business days.", "Approval takes 7 days."),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(check_grounding(policy, answer)["overall_verdict"], "CONTRADICTED")
        same = check_grounding("A pass costs ₹50.", "A pass costs INR 50.00.")
        self.assertEqual(same["overall_verdict"], "SUPPORTED")

    def test_case_07_retrieval_ignores_price_and_currency(self):
        # Put the distracting price first so a tie broken by input order fails.
        standard, express = sentences(REFERENCE)[:2]
        for claim in (CASES["07"]["answer"], "Standard shipping costs $999."):
            with self.subTest(claim=claim):
                ranked = retrieve_evidence(claim, [express, standard])
                self.assertEqual(ranked, [(standard, 1.0), (express, 0.5)])
                result = verify_claim(claim, ranked)
                self.assertEqual(result["evidence"], standard)
                self.assertEqual(result["verdict"], "CONTRADICTED")

    def test_cases_08_and_09_explicit_conflict_vs_omission(self):
        for key, verdict, detail in (("08", "CONTRADICTED", "removes"),
                                     ("09", "UNSUPPORTED", "omits")):
            with self.subTest(case=key):
                result = check_grounding(REFERENCE, CASES[key]["answer"])["claims"][0]
                self.assertEqual(result["verdict"], verdict)
                self.assertEqual(result["evidence"], sentences(REFERENCE)[2])
                self.assertIn(detail, result["reason"].lower())
                self.assertIn("unused", result["reason"])

    def test_without_receipt_finds_the_requirement(self):
        answer = "Returns are accepted without a receipt."
        claim = check_grounding(REFERENCE, answer)["claims"][0]
        self.assertEqual(claim["evidence"], "A valid receipt is required.")
        self.assertEqual(claim["verdict"], "CONTRADICTED")

    def test_empty_answer_and_empty_reference(self):
        for answer in ("", "  \n "):
            report = check_grounding(REFERENCE, answer)
            self.assertEqual(report["claims"], [])
            self.assertEqual(report["total_claims"], 0)
            self.assertIsNone(report["overall_verdict"])

        report = check_grounding("", "Membership is free.")
        self.assertEqual(report["overall_verdict"], "UNSUPPORTED")
        self.assertIsNone(report["claims"][0]["evidence"])

    def test_whitespace_capitalization_and_punctuation(self):
        policy = "Parking costs €3. Entry is free."
        answer = "  PARKING   costs  €3!   enTRy\tis free...  "
        report = check_grounding(policy, answer)
        self.assertEqual(report["overall_verdict"], "SUPPORTED")
        self.assertEqual([c["evidence"] for c in report["claims"]], sentences(policy))

    def test_supported_plus_contradicted_is_mixed(self):
        report = check_grounding("Entry costs £4. Parking costs £2.",
                                 "Entry costs £4, but parking costs £8.")
        self.assertEqual(report["overall_verdict"], "MIXED")
        self.assertEqual([c["verdict"] for c in report["claims"]], ["SUPPORTED", "CONTRADICTED"])

    def test_contradiction_returns_explanation_or_none(self):
        fact = "Tours last 2 hours."
        reason = detect_contradiction("Tours last 3 hours.", fact)
        self.assertIsInstance(reason, str)
        self.assertTrue(reason.strip())
        self.assertIsNone(detect_contradiction(fact, fact))
        self.assertIsNone(detect_contradiction(CASES["09"]["answer"], sentences(REFERENCE)[2]))

    def test_required_facts_are_reported_separately(self):
        facts = ["Registration is free.", "A valid badge is required."]
        report = check_grounding(" ".join(facts), facts[0], required_facts=facts)
        self.assertEqual(report["overall_verdict"], "SUPPORTED")
        self.assertEqual(report["missing_required"], [facts[1]])
        with self.assertRaises(ValueError):
            check_grounding(facts[0], facts[0], required_facts=[facts[1]])

    def test_unmentioned_service_price_is_unsupported(self):
        policy = "Standard postage costs $20."
        claim = "Express postage costs $40."
        self.assertIsNone(detect_contradiction(claim, policy))
        self.assertEqual(check_grounding(policy, claim)["overall_verdict"], "UNSUPPORTED")

    def test_weak_or_tied_evidence_is_insufficient(self):
        fact = "Bookings are free."
        self.assertEqual(verify_claim(fact, [(fact, 0.3)])["verdict"], "UNSUPPORTED")
        tied = check_grounding("Day tickets cost £5. Night tickets cost £8.", "Tickets cost £5.")
        self.assertEqual(tied["overall_verdict"], "UNSUPPORTED")

    def test_equivalent_durations_are_supported(self):
        for policy, answer in (
            ("Returns are allowed within 14 days.", "Returns are allowed within 2 weeks."),
            ("Access lasts 24 hours.", "Access lasts 1 day."),
            ("Support responds within 1.5 hours.", "Support responds within 90 minutes."),
            ("Trials run for 7 calendar days.", "Trials run for 1 week."),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(check_grounding(policy, answer)["overall_verdict"], "SUPPORTED")
        conflict = check_grounding("Returns are allowed within 14 days.",
                                   "Returns are allowed within 3 weeks.")["claims"][0]
        self.assertEqual(conflict["verdict"], "CONTRADICTED")
        self.assertIn("14 days", conflict["reason"])
        self.assertIn("21 days", conflict["reason"])

    def test_business_days_stay_distinct_from_calendar_and_weeks(self):
        policy = "Refunds are processed within 7 business days."
        for answer in ("Refunds are processed within 1 week.",
                       "Refunds are processed within 7 calendar days."):
            with self.subTest(answer=answer):
                self.assertEqual(check_grounding(policy, answer)["overall_verdict"], "CONTRADICTED")

    def test_no_charge_paraphrase_matches_free(self):
        policy = "The first card is free."
        for answer in (
            "There is no charge for the first card.",
            "The first card is free of charge.",
            "The first card is without a fee.",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(check_grounding(policy, answer)["overall_verdict"], "SUPPORTED")
        self.assertEqual(
            check_grounding(policy, "The first card is not free.")["overall_verdict"],
            "CONTRADICTED",
        )

    def test_off_topic_is_distinct_from_unsupported(self):
        unrelated = check_grounding(REFERENCE, "Feed the sourdough starter with flour and water.")
        self.assertEqual(unrelated["overall_verdict"], "OFF_TOPIC")
        self.assertEqual(unrelated["off_topic"], 1)
        self.assertIsNone(unrelated["claims"][0]["evidence"])
        mixed = check_grounding(
            REFERENCE, "Standard shipping costs ₹50, and sourdough needs flour and water."
        )
        self.assertEqual(mixed["overall_verdict"], "MIXED")
        self.assertEqual([c["verdict"] for c in mixed["claims"]], ["SUPPORTED", "OFF_TOPIC"])
        self.assertEqual(mixed["supported"], 1)
        self.assertEqual(mixed["off_topic"], 1)

    def test_adversarial_conflicting_conditions_and_universals(self):
        policy = "Only members can book rooms."
        for answer in ("Anyone can book rooms.", "Everyone can book rooms."):
            with self.subTest(answer=answer):
                claim = check_grounding(policy, answer)["claims"][0]
                self.assertEqual(claim["verdict"], "CONTRADICTED")
                self.assertIn("only", claim["reason"])
        self.assertEqual(
            check_grounding(
                "Unused products can be returned within 2 weeks.",
                "All products can be returned within 14 days.",
            )["overall_verdict"],
            "CONTRADICTED",
        )

    def test_adversarial_subject_confusion_with_shared_quantity(self):
        basic = "Basic plan costs $10 monthly."
        pro = "Pro plan costs $25 monthly."
        claim_text = "Basic plan costs $25 monthly."
        ranked = retrieve_evidence(claim_text, [pro, basic])
        self.assertEqual(ranked[0][0], basic)
        claim = check_grounding(f"{pro} {basic}", claim_text)["claims"][0]
        self.assertEqual(claim["verdict"], "CONTRADICTED")
        self.assertEqual(claim["evidence"], basic)

    def test_adversarial_paraphrase_double_negation_and_synonyms(self):
        self.assertEqual(
            check_grounding("Water bottles are prohibited.",
                            "Water bottles are not allowed.")["overall_verdict"],
            "SUPPORTED",
        )
        self.assertEqual(
            check_grounding("Water bottles are prohibited.",
                            "Water bottles are allowed.")["overall_verdict"],
            "CONTRADICTED",
        )
        self.assertEqual(
            check_grounding("Items are permitted within 1 week.",
                            "Products are allowed within 7 days.")["overall_verdict"],
            "SUPPORTED",
        )

    def test_adversarial_silent_omission_preserved_with_duration_normalization(self):
        claim = check_grounding(
            "Unused products can be returned within 2 weeks.",
            "Products can be returned within 14 days.",
        )["claims"][0]
        self.assertEqual(claim["verdict"], "UNSUPPORTED")
        self.assertIn("unused", claim["reason"])

    def test_multi_figure_sentence_contradiction_and_support(self):
        policy = "Basic tier costs $9 and includes 5 GB of storage."
        price_bad = check_grounding(policy, "Basic tier costs $29.")["claims"][0]
        self.assertEqual(price_bad["verdict"], "CONTRADICTED")
        self.assertIn("9 USD", price_bad["reason"])
        self.assertIn("29 USD", price_bad["reason"])
        self.assertEqual(check_grounding(policy, "Basic tier costs $9.")["overall_verdict"], "SUPPORTED")
        storage_bad = check_grounding(policy, "Basic tier includes 20 GB of storage.")["claims"][0]
        self.assertEqual(storage_bad["verdict"], "CONTRADICTED")
        self.assertIn("5 gb", storage_bad["reason"])
        self.assertIn("20 gb", storage_bad["reason"])
        self.assertEqual(
            check_grounding(policy, "Basic tier includes 5 GB of storage.")["overall_verdict"],
            "SUPPORTED",
        )
        self.assertEqual(
            check_grounding(policy, "Pro tier costs $29.")["overall_verdict"],
            "UNSUPPORTED",
        )

    def test_free_and_complimentary_vs_paid_contradiction_both_directions(self):
        for policy, answer in (
            ("Parking is complimentary.", "Parking costs $10."),
            ("Parking is free.", "Parking costs $10."),
            ("Standard shipping costs ₹50.", "Standard shipping is free."),
            ("Standard shipping costs ₹50.", "Standard shipping is complimentary."),
            ("Standard shipping costs ₹50.", "There is no charge for standard shipping."),
        ):
            with self.subTest(policy=policy, answer=answer):
                self.assertEqual(check_grounding(policy, answer)["overall_verdict"], "CONTRADICTED")
        self.assertEqual(
            check_grounding("Standard shipping costs ₹50.", "Express shipping is free.")["overall_verdict"],
            "UNSUPPORTED",
        )
        self.assertEqual(
            check_grounding("Advance reservations are permitted.", "Advance reservations are free.")["overall_verdict"],
            "UNSUPPORTED",
        )

    def test_number_words_zero_through_twenty(self):
        for policy, answer, expected in (
            ("Returns take three days.", "Returns take 3 days.", "SUPPORTED"),
            ("Visitors may borrow two maps.", "Visitors may borrow 2 maps.", "SUPPORTED"),
            ("Visitors may borrow twenty maps.", "Visitors may borrow 5 maps.", "CONTRADICTED"),
            ("No one can enter.", "No one can enter.", "SUPPORTED"),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(check_grounding(policy, answer)["overall_verdict"], expected)

    def test_numeric_ranges_inside_and_outside(self):
        for policy, answer, expected in (
            ("Delivery takes 5 to 7 days.", "Delivery takes 6 days.", "SUPPORTED"),
            ("Delivery takes 5-7 days.", "Delivery takes 6 days.", "SUPPORTED"),
            ("Delivery takes 5 to 7 days.", "Delivery takes 10 days.", "CONTRADICTED"),
            ("Delivery takes 5-7 days.", "Delivery takes 3 days.", "CONTRADICTED"),
            ("Delivery takes 5 to 7 business days.", "Delivery takes 6 business days.", "SUPPORTED"),
            ("Delivery takes 5 to 7 business days.", "Delivery takes 6 days.", "CONTRADICTED"),
        ):
            with self.subTest(policy=policy, answer=answer):
                self.assertEqual(check_grounding(policy, answer)["overall_verdict"], expected)

    def test_months_and_years_stay_distinct_from_days(self):
        for policy, answer in (
            ("Memberships renew every 1 month.", "Memberships renew every 30 days."),
            ("Warranties last 1 year.", "Warranties last 365 days."),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(check_grounding(policy, answer)["overall_verdict"], "CONTRADICTED")

    @unittest.expectedFailure
    def test_known_limitation_role_swap(self):
        report = check_grounding(
            "The customer pays the supplier.",
            "The supplier pays the customer.",
        )
        self.assertEqual(report["overall_verdict"], "UNSUPPORTED")

    @unittest.expectedFailure
    def test_known_limitation_unlisted_silent_qualifier(self):
        report = check_grounding(
            "Only sealed boxes qualify.",
            "Only boxes qualify.",
        )
        self.assertEqual(report["overall_verdict"], "UNSUPPORTED")

    def test_all_with_need_does_not_falsely_contradict_required(self):
        # Exact topic match is SUPPORTED; unmentioned subject term stays conservative UNSUPPORTED.
        self.assertEqual(
            check_grounding("A valid receipt is required for all returns.",
                            "All returns need a valid receipt.")["overall_verdict"],
            "SUPPORTED",
        )
        claim = check_grounding("A valid receipt is required.",
                                "All returns need a valid receipt.")["claims"][0]
        self.assertNotEqual(claim["verdict"], "CONTRADICTED")
        self.assertEqual(claim["verdict"], "UNSUPPORTED")
        self.assertEqual(
            check_grounding("A valid receipt is required.",
                            "A valid receipt is optional.")["overall_verdict"],
            "CONTRADICTED",
        )

    def test_header_line_ignored_when_policy_has_punctuated_sentences(self):
        policy = "Acme Store — Return & Shipping Policy\nReturn shipping costs $8."
        claim = check_grounding(policy, "Return shipping is free.")["claims"][0]
        self.assertEqual(claim["evidence"], "Return shipping costs $8.")
        self.assertEqual(claim["verdict"], "CONTRADICTED")
        unpunctuated = check_grounding("Return shipping costs $8",
                                       "Return shipping is free.")["claims"][0]
        self.assertEqual(unpunctuated["verdict"], "CONTRADICTED")


if __name__ == "__main__":
    unittest.main()
