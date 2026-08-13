"""The benchmark's own scorers, tested — because a scorer bug corrupts every number it reports.

``tests/answer_eval.py`` is network-dependent and lives outside ``unittest discover``, but
the functions it scores WITH are pure comparisons over strings and rows, so they belong in
the hermetic suite. The tolerance rule in particular is load-bearing in both directions: too
tight and correct rounding is reported as a hallucinated number, too loose and a fabricated
figure finds some unrelated evidence number to match against.
"""

from __future__ import annotations

import os
import sys
import unittest

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)

from answer_eval_kit import scorers  # noqa: E402
from answer_eval_kit import stats  # noqa: E402


ENVELOPE = {
    "context_text": (
        "## Measured Room Facts\n"
        '{"metric": "pm25", "rows": [{"pm25": 9.19, "pm25_max": 14.10, "co2": 812.0}]}\n'
        "## Threshold Assessment (computed — authoritative)\n"
        "- PM2.5 9.19 μg/m³ — WITHIN the 12 μg/m³ limit [3]\n"
    ),
    "rows": [{"pm25": 9.19, "co2": 812.0}],
    "payload": {"metric": "pm25"},
    "indexed_sources": [
        {"index": 3, "source_key": "RESET_AIR_V2_PM25", "metric": "pm25",
         "threshold_value": 12.0, "threshold_unit": "μg/m³", "threshold_type": "max",
         "citation_tier": "regulatory", "source_label": "RESET Air v2.1"},
    ],
}


class NumericGroundingTests(unittest.TestCase):
    def test_rounded_restatement_traces(self):
        """"9.2" is an honest way to write 9.19 and must not count as fabricated."""
        result = {o.metric: o for o in scorers.score_numeric_grounding("PM2.5 averaged 9.2 μg/m³.", ENVELOPE)}
        self.assertEqual(result["hallucinated_number_rate"].numerator, 0)

    def test_number_absent_from_evidence_is_flagged(self):
        result = {o.metric: o for o in scorers.score_numeric_grounding(
            "PM2.5 averaged 17.9 μg/m³.", ENVELOPE)}
        self.assertEqual(result["hallucinated_number_rate"].numerator, 1)
        self.assertIn("17.9", result["hallucinated_number_rate"].detail)

    def test_precision_beyond_the_evidence_is_flagged(self):
        """"9.87" is not a rounding of 9.19 — the tolerance must not stretch that far."""
        result = {o.metric: o for o in scorers.score_numeric_grounding(
            "PM2.5 averaged 9.87 μg/m³.", ENVELOPE)}
        self.assertEqual(result["hallucinated_number_rate"].numerator, 1)

    def test_metric_names_carrying_digits_are_not_measurements(self):
        """PM2.5 and CO2 are names. Counting their digits would score noise."""
        result = {o.metric: o for o in scorers.score_numeric_grounding(
            "PM2.5 and CO2 are both fine.", ENVELOPE)}
        self.assertEqual(result, {}, "no measurement numbers should have been extracted")

    def test_citation_markers_are_not_measurements(self):
        result = {o.metric: o for o in scorers.score_numeric_grounding(
            "PM2.5 is within its limit [3].", ENVELOPE)}
        self.assertEqual(result, {})


class CitationTests(unittest.TestCase):
    def test_marker_without_a_source_fails_precision(self):
        rows = {o.metric: o for o in scorers.score_citations(
            "PM2.5 is fine [3] and CO2 is fine [9].", [{"index": 3}], [], ENVELOPE)}
        self.assertEqual(rows["citation_precision"].numerator, 1)
        self.assertEqual(rows["citation_precision"].denominator, 2)

    def test_grouped_markers_are_split(self):
        self.assertEqual(scorers.cited_indices("fine [3, 4] and [7]"), [3, 4, 7])


class MandatoryCoverageTests(unittest.TestCase):
    def test_a_flagged_metric_must_be_named(self):
        envelope = dict(ENVELOPE)
        envelope["rows"] = [{"pm25": 30.0}]        # above the 12 μg/m³ limit => EXCEEDS
        envelope["payload"] = {"metric": "pm25"}
        missing = scorers.score_mandatory_coverage("Everything looks fine today.", envelope)
        self.assertTrue(missing)
        self.assertEqual(missing[0].numerator, 0)
        naming = scorers.score_mandatory_coverage("PM2.5 is elevated today.", envelope)
        self.assertEqual(naming[0].numerator, naming[0].denominator)

    def test_within_range_metrics_are_not_mandatory(self):
        """Only what needs attention is mandatory — the collapse concession is deliberate."""
        envelope = dict(ENVELOPE)
        envelope["rows"] = [{"pm25": 9.19}]        # within its 12 μg/m³ limit, nothing else on screen
        self.assertEqual(scorers.score_mandatory_coverage("All good.", envelope), [])

    def test_a_metric_with_no_threshold_in_its_unit_is_still_mandatory(self):
        """`unrated` is not `fine`: a number nothing graded must still reach the reader."""
        envelope = dict(ENVELOPE)
        envelope["rows"] = [{"pm25": 9.19, "co2": 812.0}]   # no CO2 source in the pack
        rows = scorers.score_mandatory_coverage("Air quality is good.", envelope)
        self.assertEqual([rows[0].numerator, rows[0].denominator], [0, 1])
        self.assertIn("co2", rows[0].detail)


class VerdictScreenTests(unittest.TestCase):
    def test_exceeds_narrated_as_within_is_caught(self):
        envelope = dict(ENVELOPE)
        envelope["rows"] = [{"pm25": 30.0}]
        rows = scorers.score_verdict_consistency("PM2.5 is well within the recommended range.", envelope)
        self.assertLess(rows[0].numerator, rows[0].denominator)

    def test_correct_narration_passes(self):
        envelope = dict(ENVELOPE)
        envelope["rows"] = [{"pm25": 30.0}]
        rows = scorers.score_verdict_consistency("PM2.5 exceeds the recommended limit.", envelope)
        self.assertEqual(rows[0].numerator, rows[0].denominator)


class RoleContractTests(unittest.TestCase):
    def test_occupant_may_not_see_index_acronyms(self):
        rows = {o.metric: o for o in scorers.score_role_contract(
            "The IAQ Sub-index is 93.", "occupant", ENVELOPE)}
        self.assertEqual(rows["role_no_index_acronyms"].numerator, 0.0)

    def test_researcher_may(self):
        rows = {o.metric: o for o in scorers.score_role_contract(
            "The IAQ Sub-index is 93.", "researcher", ENVELOPE)}
        self.assertNotIn("role_no_index_acronyms", rows)


class AgencyClaimTests(unittest.TestCase):
    def test_claiming_someone_is_acting_fails(self):
        for sentence in (
            "The building team is monitoring the situation.",
            "Facilities have been notified.",
            "The facilities team is reviewing the ventilation system.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(scorers.score_agency_claims(sentence)[0].numerator, 0.0)

    def test_recommending_a_check_is_allowed(self):
        allowed = "It is worth having facilities check the ventilation."
        self.assertEqual(scorers.score_agency_claims(allowed)[0].numerator, 1.0)


class StatsTests(unittest.TestCase):
    def test_wilson_stays_inside_the_unit_interval(self):
        interval = stats.wilson(50, 50)
        self.assertLessEqual(interval.high, 1.0)
        self.assertLess(interval.low, 1.0)

    def test_cluster_bootstrap_is_wider_than_naive_pooling(self):
        """Correlated observations inside a case must widen the interval, not narrow it."""
        clustered = stats.cluster_bootstrap_ratio([(10, 10)] * 5 + [(0, 10)] * 5)
        pooled = stats.wilson(50, 100)
        self.assertGreater(clustered.high - clustered.low, pooled.high - pooled.low)

    def test_benjamini_hochberg_controls_at_the_rank(self):
        # m=4, q=0.05: rank 1 needs p<=0.0125, rank 2 needs p<=0.025 — 0.04 misses.
        keep = stats.benjamini_hochberg([0.001, 0.04, 0.5, 0.9], q=0.05)
        self.assertEqual(keep, [True, False, False, False])
        # …and the step-up property: a later rank passing rescues the ones below it.
        self.assertEqual(stats.benjamini_hochberg([0.001, 0.02, 0.03, 0.9], q=0.05),
                         [True, True, True, False])

    def test_ppi_recovers_the_human_mean_when_the_judge_is_biased(self):
        judge_all = [1.0] * 100                      # judge says everything passes
        judge_labeled = [1.0] * 20
        human_labeled = [1.0] * 16 + [0.0] * 4       # humans find 80%
        estimate = stats.ppi_mean(judge_all, judge_labeled, human_labeled)
        self.assertAlmostEqual(estimate.point, 0.8, places=6)

    def test_gwet_ac1_survives_high_prevalence_where_kappa_collapses(self):
        a = ["PASS"] * 95 + ["FAIL"] * 5
        b = ["PASS"] * 93 + ["FAIL"] * 2 + ["PASS"] * 2 + ["FAIL"] * 3
        self.assertGreater(stats.gwet_ac1(a, b), stats.cohen_kappa(a, b))


if __name__ == "__main__":
    unittest.main()
