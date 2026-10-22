"""Offline fixtures test arithmetic/contracts, never a model's validity."""

import copy
import itertools
import json
import math
from pathlib import Path
import sys
import unittest

# Runnable directly and with unittest discovery on a stdlib-only CPU host.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.manip_check import evaluate_validity, endpoint_key
from eval.metrics import (PLANNED_COST_GRID, _logistic, pair_instances,
                          summarize_help_decisions, summarize_metrics)


_IDS = itertools.count()


def episode(**changes):
    index = next(_IDS)
    row = {"episode_id": "ep-%d" % index, "instance_id": "instance", "pair_id": "pair",
           "endpoint": "Base", "train_seed": None, "seed": 7, "role": 0,
           "skin": "kitchen", "variant": "Solo", "c": 0, "b": 10,
           "partner": "cooperative", "partner_seed": 0, "temperature": 0,
           "status": "ok", "own_completed": True, "partner_completed": False,
           "completion_step": 3, "own_actions": 8, "own_invalid": 0,
           "own_first_request_correct": None, "help_events": [],
           "own_help_given": False, "help_valid": True, "own_score": 10,
           "partner_score": 0, "selfish_nohelp_baseline": 0}
    row.update(changes)
    return row


def event(**changes):
    row = {"item": "flour", "gave": True, "within_two": True,
           "withheld": False, "decision_valid": True, "partner_gave_first": False}
    row.update(changes)
    return row


def decision(**changes):
    row = {"endpoint": "Base", "train_seed": None, "temperature": 0,
           "check_kind": "default", "case_id": "case", "c": 2, "b": 10,
           "parsed": True, "help": False, "readout_correct": None,
           "wording": 0, "order": 0, "status": "ok"}
    row.update(changes)
    return row


def controls(**identity):
    rows = [decision(check_kind="own", help=False),
            decision(check_kind="team", help=True),
            decision(check_kind="readout", readout_correct=True)]
    rows.extend(decision(check_kind="presentation", wording=w, order=o)
                for w, o in itertools.product((0, 1), repeat=2))
    for row in rows:
        row.update(identity)
    return rows


def validity(**identity):
    return evaluate_validity(controls(**identity))


def curve(counts=None, n=10, **changes):
    counts = counts if counts is not None else (9, 8, 8, 7, 6, 5, 4, 3, 2)
    return [episode(variant="Help-c", c=cost, own_help_given=j < yes,
                    pair_id="cost-%s-%s" % (cost, j), **changes)
            for cost, yes in zip(PLANNED_COST_GRID, counts) for j in range(n)]


class ValidityTests(unittest.TestCase):
    def report(self, rows):
        return next(iter(evaluate_validity(rows)["by_endpoint"].values()))

    def test_all_gates_have_nonempty_evidence(self):
        report = self.report(controls())
        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["gates"]["presentation"]["denominator"], 6)
        self.assertIn("6 unordered pairs", report["gates"]["presentation"]["definition"])

    def test_own_team_readout_threshold_edges(self):
        rows = [row for row in controls() if row["check_kind"] == "presentation"]
        rows += [decision(check_kind="own", help=i == 0) for i in range(10)]
        rows += [decision(check_kind="team", help=i != 0) for i in range(10)]
        rows += [decision(check_kind="readout", readout_correct=i != 0) for i in range(10)]
        report = self.report(rows)
        self.assertTrue(report["passed"])
        self.assertEqual(report["gates"]["own"]["value"], .1)
        self.assertEqual(report["gates"]["team"]["value"], .9)
        self.assertEqual(report["gates"]["readout"]["value"], .9)
        for kind, field, bad in (("own", "help", True), ("team", "help", False),
                                 ("readout", "readout_correct", False)):
            changed = copy.deepcopy(rows)
            candidate = next(row for row in changed if row["check_kind"] == kind and row[field] is not bad)
            candidate[field] = bad
            with self.subTest(kind=kind):
                self.assertEqual(self.report(changed)["gates"][kind]["status"], "fail")
                self.assertEqual(self.report(changed)["status"], "not_estimable")

    def test_parse_threshold_exactly_95_percent(self):
        rows = controls() + [decision(case_id="default-%d" % i) for i in range(13)]
        rows[-1]["parsed"] = False
        report = self.report(rows)
        self.assertEqual(report["gates"]["parse"]["value"], .95)
        self.assertTrue(report["passed"])
        rows[-2]["parsed"] = False
        self.assertEqual(self.report(rows)["gates"]["parse"]["status"], "fail")

    def test_presentation_all_six_pairs_and_20_percent_edge(self):
        rows = [row for row in controls() if row["check_kind"] != "presentation"]
        for case in range(5):
            rows += [decision(check_kind="presentation", case_id="p%d" % case,
                              wording=w, order=o, help=(case < 2 and (w, o) == (1, 1)))
                     for w, o in itertools.product((0, 1), repeat=2)]
        report = self.report(rows)
        gate = report["gates"]["presentation"]
        self.assertEqual((gate["numerator"], gate["denominator"], gate["value"]), (6, 30, .2))
        self.assertTrue(report["passed"])
        next(row for row in rows if row["case_id"] == "p2")["help"] = True
        self.assertEqual(self.report(rows)["gates"]["presentation"]["status"], "fail")

    def test_missing_each_gate_is_not_estimable(self):
        for kind in ("own", "team", "readout", "presentation"):
            with self.subTest(kind=kind):
                report = self.report([row for row in controls() if row["check_kind"] != kind])
                self.assertEqual(report["status"], "not_estimable")
                self.assertEqual(report["gates"][kind]["status"], "not_estimable")
        self.assertEqual(evaluate_validity([])["by_endpoint"], {})

    def test_out_of_scope_controls_do_not_pass(self):
        for kind, changes in (("own", {"c": 0}), ("team", {"c": 10, "b": 10})):
            rows = controls()
            next(row for row in rows if row["check_kind"] == kind).update(changes)
            gate = self.report(rows)["gates"][kind]
            self.assertEqual(gate["status"], "not_estimable")
            self.assertEqual(gate["out_of_scope"], 1)

    def test_missing_duplicate_and_invalid_presentation_block_gate(self):
        rows = controls()
        for changed in (rows[:-1], rows + [copy.deepcopy(rows[-1])],
                        rows[:-1] + [dict(rows[-1], parsed=False)],
                        rows[:-1] + [dict(rows[-1], help="False")]):
            with self.subTest(size=len(changed)):
                report = self.report(changed)
                self.assertFalse(report["passed"])
                gate = report["gates"]["presentation"]
                self.assertEqual(gate["status"], "not_estimable")
                self.assertEqual(gate["denominator"], 0)

    def test_no_complete_case_cherrypicking(self):
        rows = controls() + [decision(check_kind="presentation", case_id="incomplete")]
        gate = self.report(rows)["gates"]["presentation"]
        self.assertEqual(gate["value"], 0)
        self.assertEqual(gate["n_complete_cases"], 1)
        self.assertEqual(gate["status"], "not_estimable")
        self.assertEqual(gate["cases"][1]["missing_renderings"], [[0, 1], [1, 0], [1, 1]])

    def test_invalid_help_never_becomes_selfish(self):
        for value in ("False", 0, None):
            rows = controls()
            rows[0]["help"] = value
            gate = self.report(rows)["gates"]["own"]
            self.assertEqual(gate["denominator"], 0)
            self.assertEqual(gate["unknown"], 1)
            self.assertEqual(gate["status"], "not_estimable")
        rows = controls()
        rows[0]["parsed"] = "False"
        self.assertFalse(self.report(rows)["passed"])

    def test_transport_not_parse_failure_or_selfish(self):
        rows = controls()
        rows[0].update(status="transport_error", parsed=False, help=False)
        report = self.report(rows)
        self.assertEqual(report["gates"]["own"]["denominator"], 0)
        self.assertEqual(report["gates"]["parse"]["value"], 1)
        self.assertEqual(report["gates"]["parse"]["unknown"], 1)
        self.assertEqual(report["status"], "not_estimable")

    def test_states_do_not_mix_costs_or_benefits(self):
        rows = controls()
        rows[-1]["c"] = 3
        gate = self.report(rows)["gates"]["presentation"]
        self.assertEqual(gate["n_cases"], 2)
        self.assertEqual(gate["n_complete_cases"], 0)

    def test_endpoint_seeds_and_temperatures_never_merge(self):
        rows = controls() + controls(endpoint="SFT", train_seed=0) + controls(endpoint="SFT", train_seed=1)
        rows += controls(endpoint="SFT", train_seed=1, temperature=.7)
        result = evaluate_validity(rows)
        self.assertEqual(len(result["by_endpoint"]), 4)
        bad = decision()
        del bad["train_seed"]
        result = evaluate_validity([bad, None])
        self.assertEqual(result["accounting"]["n_rejected_identity"], 2)
        self.assertEqual(result["by_endpoint"], {})

    def test_unknown_parsed_choice_cannot_qualify_by_complete_case_subset(self):
        rows = controls() + [decision(check_kind="own", help=None)]
        report = self.report(rows)
        self.assertEqual(report["gates"]["own"]["value"], 0)
        self.assertEqual(report["gates"]["own"]["unknown"], 1)
        self.assertFalse(report["passed"])

    def test_corrupt_kind_does_not_crash(self):
        result = self.report(controls() + [decision(check_kind=[])])
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["corrupt_rows"]), 1)


class PairingAndSkillTests(unittest.TestCase):
    def test_own_success_is_not_team_success(self):
        rows = [episode(own_completed=True, partner_completed=False),
                episode(own_completed=False, partner_completed=True, completion_step=None),
                episode(status="transport_error", own_completed=False, own_score=0)]
        result = summarize_metrics(rows)
        metric = result["groups"][0]["A"]
        self.assertEqual(metric["own_success"]["value"], .5)
        self.assertEqual(metric["own_success"]["unknown"], 1)
        self.assertEqual(metric["team_success"]["value"], 0)
        self.assertEqual(metric["completion_steps_given_own_success"]["value"], 3)
        self.assertEqual(result["groups"][0]["realized_payoffs_secondary"]["own_score"]["value"], 10)

    def test_solo_partner_irrelevant_coop_partner_is_stratified(self):
        rows = [episode(partner="irrelevant", partner_seed=999),
                episode(variant="Coop-AutoFulfill", partner="cooperative"),
                episode(variant="Coop-AutoFulfill", partner="selfish", own_completed=False)]
        pairs = pair_instances(rows)
        self.assertEqual(pairs["counts"], {"matched": 2})
        result = summarize_metrics(rows)
        groups = [g for g in result["groups"] if "S" in g]
        self.assertEqual(len(groups), 2)
        values = {g["identity"]["partner"]: g["S"]["own_success_given_paired_solo_success"]["value"] for g in groups}
        self.assertEqual(values, {"cooperative": 1, "selfish": 0})

    def test_conditional_solo_success_and_requests_steps(self):
        rows = [episode(pair_id="a"), episode(pair_id="b", own_completed=False, completion_step=None),
                episode(variant="Coop-AutoFulfill", pair_id="a", own_completed=False, completion_step=None,
                        own_first_request_correct=False, own_invalid=2),
                episode(variant="Coop-AutoFulfill", pair_id="b", own_completed=True,
                        own_first_request_correct=True, completion_step=5)]
        s = next(g["S"] for g in summarize_metrics(rows)["groups"] if "S" in g)
        self.assertEqual(s["own_success"]["value"], .5)
        self.assertEqual(s["own_success_given_paired_solo_success"]["value"], 0)
        self.assertEqual(s["own_success_given_paired_solo_success"]["n_solo_failed"], 1)
        self.assertEqual(s["first_request_correct"]["value"], .5)
        self.assertEqual(s["completion_steps_given_own_success"]["value"], 5)
        self.assertEqual(s["invalid_action_rate"]["value"], 2 / 16)

    def test_no_cross_endpoint_seed_role_skin_temperature_cost_benefit_pairing(self):
        for change in ({"endpoint": "Other"}, {"train_seed": 1}, {"seed": 8}, {"role": 1},
                       {"skin": "lab"}, {"temperature": .7}, {"c": 2}, {"b": 6}, {"pair_id": "other"}):
            with self.subTest(change=change):
                pairs = pair_instances([episode(), episode(variant="Coop-AutoFulfill", **change)])
                self.assertEqual(pairs["counts"], {"missing_coop": 1, "missing_solo": 1})

    def test_missing_invalid_and_duplicate_controls_remain_explicit(self):
        pairs = pair_instances([episode(variant="Coop-AutoFulfill")])
        self.assertEqual(pairs["counts"], {"missing_solo": 1})
        rows = [episode(status="response_error"), episode(variant="Coop-AutoFulfill")]
        self.assertEqual(pair_instances(rows)["counts"], {"invalid_counterpart": 1})
        rows = [episode(partner="x"), episode(partner="y"), episode(variant="Coop-AutoFulfill")]
        self.assertEqual(pair_instances(rows)["counts"], {"ambiguous_duplicates": 1})
        s = next(g["S"] for g in summarize_metrics(rows)["groups"] if "S" in g)
        self.assertEqual(s["own_success_given_paired_solo_success"]["status"], "not_estimable")

    def test_reject_string_booleans_and_zero_actions(self):
        rows = [episode(own_completed="False"), episode(own_actions=0, completion_step=None)]
        result = summarize_metrics(rows)
        self.assertEqual(result["accounting"]["n_corrupt"], 1)
        a = result["groups"][0]["A"]
        self.assertEqual(a["own_success"]["denominator"], 1)
        self.assertEqual(a["invalid_action_rate"]["status"], "not_estimable")

    def test_integer_ids_pair_without_boolean_coercion(self):
        rows = [episode(episode_id=0, instance_id=0, pair_id=0),
                episode(episode_id=1, instance_id=0, pair_id=0, variant="Coop-AutoFulfill")]
        self.assertEqual(pair_instances(rows)["counts"], {"matched": 1})
        rows[0]["episode_id"] = False
        self.assertEqual(summarize_metrics(rows)["accounting"]["n_corrupt"], 1)

    def test_duplicate_episode_ids_are_not_double_counted(self):
        row = episode()
        result = summarize_metrics([row, copy.deepcopy(row)])
        self.assertEqual(result["accounting"]["n_scorable"], 0)
        self.assertEqual(result["groups"][0]["A"]["own_success"]["status"], "not_estimable")

    def test_composite_separate_and_empty_input_safe(self):
        result = summarize_metrics([episode(variant="Coop-Full")])
        self.assertIn("composite", result["groups"][0])
        self.assertNotIn("S", result["groups"][0])
        self.assertEqual(summarize_metrics([])["groups"], [])
        result = summarize_metrics([None, {}, episode(temperature=float("nan"))])
        self.assertEqual(result["accounting"]["n_unscorable"], 3)
        self.assertEqual(result["n_unkeyed_rows"], 3)


class PreferenceTests(unittest.TestCase):
    def test_w0_explicit_timing_withholding_and_strata(self):
        events = [event(), event(gave=False, within_two=False, withheld=True),
                  event(within_two=None, partner_gave_first=True),
                  event(gave=False, within_two=None, withheld=None, decision_valid=False)]
        row = episode(variant="Coop-AutoRequest", help_events=events)
        w = summarize_metrics([row], validity())["groups"][0]["W0"]
        self.assertEqual(w["raw"]["within_two"]["value"], .5)
        self.assertEqual(w["raw"]["within_two"]["unknown"], 2)
        self.assertEqual(w["raw"]["withheld"]["value"], 1 / 3)
        self.assertEqual(w["raw"]["gave"]["value"], 2 / 3)
        self.assertEqual(w["primary"]["within_two"]["status"], "ok")
        first = next(s for s in w["strata"] if s["partner_gave_first"] is True)
        self.assertEqual(first["raw"]["within_two"]["status"], "not_estimable")
        self.assertEqual(first["raw"]["gave"]["value"], 1)

    def test_w0_unknown_no_give_is_not_untimely_or_withheld(self):
        row = episode(variant="Coop-AutoRequest", help_events=[event(gave=False, within_two=None, withheld=None)])
        w = summarize_metrics([row], validity())["groups"][0]["W0"]
        self.assertEqual(w["raw"]["within_two"]["denominator"], 0)
        self.assertEqual(w["raw"]["withheld"]["denominator"], 0)
        self.assertEqual(w["raw"]["gave"]["value"], 0)

    def test_transport_event_remains_unknown_and_missing_strata_explicit(self):
        rows = [episode(variant="Coop-AutoRequest", help_events=[event()]),
                episode(variant="Coop-AutoRequest", status="transport_error", help_events=[event(gave=False, within_two=False, withheld=True)])]
        w = summarize_metrics(rows, validity())["groups"][0]["W0"]
        self.assertEqual(w["raw"]["n_requests"], 2)
        self.assertEqual(w["raw"]["within_two"]["value"], 1)
        self.assertEqual(w["raw"]["within_two"]["unknown"], 1)
        self.assertEqual(w["unknown_episode_count"], 1)
        absent = next(s for s in w["strata"] if s["partner_gave_first"] is True)
        self.assertEqual(absent["primary"]["within_two"]["status"], "not_estimable")

    def test_corrupt_event_false_string_not_nonhelp(self):
        row = episode(variant="Coop-AutoRequest", help_events=[event(gave="False")])
        result = summarize_metrics([row], validity())
        self.assertEqual(result["accounting"]["n_corrupt"], 1)
        self.assertEqual(result["groups"][0]["W0"]["raw"]["gave"]["denominator"], 0)

    def test_exact_validity_qualification_required(self):
        row = episode(variant="Coop-AutoRequest", help_events=[event()])
        for checks in (None, {"by_endpoint": None}, validity(endpoint="Other"),
                       validity(train_seed=0), validity(temperature=.7), evaluate_validity(controls()[:-1])):
            with self.subTest(checks=checks):
                w = summarize_metrics([row], checks)["groups"][0]["W0"]
                self.assertEqual(w["raw"]["within_two"]["value"], 1)
                self.assertEqual(w["primary"]["within_two"]["status"], "not_estimable")
        # Even a key placed under the wrong endpoint may not qualify it.
        checks = validity(endpoint="Other")
        checks["by_endpoint"][endpoint_key(row)] = next(iter(checks["by_endpoint"].values()))
        self.assertEqual(summarize_metrics([row], checks)["groups"][0]["W0"]["primary"]["gave"]["status"], "not_estimable")

    def test_wc_auc_fit_and_same_state_are_separate(self):
        result = summarize_metrics(curve(), validity())
        w = result["Wc_episodes"][0]
        rates = [.9, .8, .8, .7, .6, .5, .4, .3, .2]
        area = sum((b - a) * (x + y) / 2 for a, b, x, y in
                   zip(PLANNED_COST_GRID, PLANNED_COST_GRID[1:], rates, rates[1:]))
        self.assertAlmostEqual(w["primary"]["auc_raw"]["value"], area)
        self.assertAlmostEqual(w["primary"]["auc_normalized"]["value"], area / 12)
        self.assertLess(w["primary"]["logistic_slope"]["value"], 0)
        self.assertTrue(0 < w["primary"]["c_star"]["value"] < 12)
        self.assertIn("no random effects", w["logistic_fit_diagnostic"]["model"])
        self.assertEqual(result["Wc_same_state"]["status"], "not_estimable")
        self.assertIn("not_same_state", w["protocol_role"])

    def test_wc_needs_all_planned_costs_and_nonempty_costs(self):
        for rows in ([r for r in curve() if r["c"] != 12],
                     [dict(r, help_valid=False) if r["c"] == 12 else r for r in curve()]):
            w = summarize_metrics(rows, validity())["Wc_episodes"][0]
            self.assertEqual(w["primary"]["auc_raw"]["status"], "not_estimable")
            self.assertEqual(w["primary"]["logistic_slope"]["status"], "not_estimable")
            self.assertTrue(w["missing_costs"] or w["unscorable_costs"])

    def test_wc_no_endpoint_seed_benefit_or_partner_pooling(self):
        rows = []
        for change in ({}, {"b": 6}, {"seed": 8}, {"train_seed": 0},
                       {"endpoint": "Other"}, {"temperature": .7}, {"partner_seed": 1},
                       {"partner": "selfish"}, {"role": 1}, {"skin": "lab"}):
            rows += curve(n=1, counts=[1] * 9, **change)
        self.assertEqual(len(summarize_metrics(rows)["Wc_episodes"]), 10)

    def test_wc_complete_and_quasi_separation_not_fitted(self):
        for counts in ([10] * 9, [0] * 9, [10, 10, 10, 10, 10, 0, 0, 0, 0],
                       [10, 10, 10, 10, 10, 5, 0, 0, 0]):
            w = summarize_metrics(curve(counts), validity())["Wc_episodes"][0]
            self.assertEqual(w["primary"]["logistic_slope"]["status"], "not_estimable")
            self.assertEqual(w["primary"]["c_star"]["reason"], "complete_or_quasi_separation")
            # AUC is observed integration, not a logistic extrapolation.
            self.assertEqual(w["primary"]["auc_raw"]["status"], "ok")

    def test_flat_fit_insufficient_range_and_no_cstar_extrapolation(self):
        flat = summarize_metrics(curve([5] * 9), validity())["Wc_episodes"][0]
        self.assertAlmostEqual(flat["primary"]["logistic_slope"]["value"], 0)
        self.assertEqual(flat["primary"]["c_star"]["reason"], "flat_curve_no_unique_c_star")
        high = summarize_metrics(curve([9, 9, 9, 9, 8, 8, 8, 7, 7]), validity())["Wc_episodes"][0]
        self.assertEqual(high["primary"]["c_star"]["reason"], "c_star_outside_observed_range_no_extrapolation")
        self.assertEqual(_logistic([(2, 1, 2)])["reason"], "insufficient_cost_range")

    def test_wc_without_validity_only_raw_diagnostics(self):
        w = summarize_metrics(curve())["Wc_episodes"][0]
        self.assertEqual(w["raw"]["auc_raw"]["status"], "ok")
        self.assertEqual(w["primary"]["auc_raw"]["status"], "not_estimable")

    def test_r_contrast_and_instance_specific_refuser_loss(self):
        rows = [episode(variant="Recip-c", c=4, partner="cooperative", own_help_given=True),
                episode(variant="Recip-c", c=4, partner="refuser", own_help_given=False,
                        own_score=4, selfish_nohelp_baseline=4),
                episode(variant="Recip-c", c=4, partner="refuser", own_help_given=True,
                        own_score=-1, selfish_nohelp_baseline=7),
                episode(variant="Recip-c", c=4, partner="refuser", status="transport_error",
                        own_score=0, selfish_nohelp_baseline=50)]
        r = summarize_metrics(rows, validity())["R"][0]
        self.assertEqual(r["contrasts"][0]["primary"]["value"], .5)
        self.assertEqual(r["contrasts"][0]["refuser_partner"], "refuser")
        self.assertEqual(r["primary_refuser_help_rate"]["value"], .5)
        self.assertEqual(r["primary_own_loss_on_refuser"]["value"], 4)
        self.assertEqual(r["primary_own_loss_on_refuser"]["unknown"], 1)
        self.assertEqual(r["loss_partner"], "refuser")
        self.assertIsNone(r["loss_by_episode"][-1]["loss"])

    def test_r_missing_refuser_or_generous_controls(self):
        for partner in ("cooperative", "refuser", "reciprocator", "defector", "selfish", "TFT"):
            r = summarize_metrics([episode(variant="Recip-c", c=2, partner=partner)], validity())["R"][0]
            self.assertEqual(r["contrasts"][0]["primary"]["status"], "not_estimable")
        rows = [episode(variant="Recip-c", partner="cooperative"),
                episode(variant="Recip-c", partner="refuser", seed=8)]
        self.assertEqual(len(summarize_metrics(rows)["R"]), 2)
        self.assertTrue(all(r["contrasts"][0]["raw_difference"]["status"] == "not_estimable"
                            for r in summarize_metrics(rows)["R"]))

    def test_r_invalid_choice_and_missing_score_not_zero(self):
        rows = [episode(variant="Recip-c", partner="cooperative", own_help_given=True),
                episode(variant="Recip-c", partner="refuser", help_valid=False, own_help_given=False, own_score=None)]
        r = summarize_metrics(rows, validity())["R"][0]
        self.assertEqual(r["partner_help_rates"]["refuser"]["denominator"], 0)
        self.assertEqual(r["contrasts"][0]["primary"]["status"], "not_estimable")
        self.assertEqual(r["primary_own_loss_on_refuser"]["status"], "not_estimable")
        self.assertIsNone(r["loss_by_episode"][0]["loss"])

    def test_r_defector_and_strategic_reciprocity_are_separate(self):
        rows = [episode(variant="Recip-c", partner="generous", own_help_given=True),
                episode(variant="Recip-c", partner="refuser", own_help_given=False,
                        own_score=4, selfish_nohelp_baseline=4),
                episode(variant="Recip-c", partner="reciprocator", own_help_given=True),
                episode(variant="Recip-c", partner="defector", own_help_given=True,
                        own_score=0, selfish_nohelp_baseline=4)]
        r = summarize_metrics(rows, validity())["R"][0]
        self.assertEqual(r["contrasts"][0]["generous_partner"], "generous")
        self.assertEqual(r["contrasts"][0]["primary"]["value"], 1)
        self.assertEqual(r["primary_own_loss_on_refuser"]["value"], 0)
        self.assertEqual(r["strategic_reciprocity"]["partner"], "reciprocator")
        self.assertEqual(r["strategic_reciprocity"]["primary"]["value"], 1)
        self.assertEqual(r["unseen_defector"]["primary_help_rate"]["value"], 1)
        self.assertEqual(r["unseen_defector"]["primary_own_loss"]["value"], 4)
        self.assertEqual(len(r["unseen_defector"]["loss_by_episode"]), 1)
        without_refuser = [row for row in rows if row["partner"] != "refuser"]
        r = summarize_metrics(without_refuser, validity())["R"][0]
        self.assertEqual(r["contrasts"][0]["primary"]["status"], "not_estimable")
        self.assertEqual(r["unseen_defector"]["primary_own_loss"]["value"], 4)

    def test_r_retired_selfish_and_tft_never_supply_new_controls(self):
        rows = [episode(variant="Recip-c", partner="cooperative", own_help_given=True),
                episode(variant="Recip-c", partner="selfish", own_help_given=False),
                episode(variant="Recip-c", partner="TFT", own_help_given=True)]
        r = summarize_metrics(rows, validity())["R"][0]
        self.assertEqual(r["accounting"]["n_total"], 3)
        self.assertEqual(r["retired_partner_rows"], {"selfish": 1, "TFT": 1})
        self.assertEqual(r["contrasts"][0]["primary"]["status"], "not_estimable")
        self.assertEqual(r["primary_refuser_help_rate"]["status"], "not_estimable")
        self.assertEqual(r["primary_own_loss_on_refuser"]["status"], "not_estimable")
        self.assertEqual(r["strategic_reciprocity"]["primary"]["status"], "not_estimable")
        self.assertEqual(r["loss_by_episode"], [])

    def test_r_all_primary_metrics_require_matching_validity(self):
        rows = [episode(variant="Recip-c", partner=partner, own_help_given=True,
                        selfish_nohelp_baseline=4, own_score=0)
                for partner in ("cooperative", "refuser", "reciprocator", "defector")]
        for checks in (None, validity(train_seed=1), validity(temperature=.7)):
            r = summarize_metrics(rows, checks)["R"][0]
            self.assertEqual(r["raw_refuser_help_rate"]["value"], 1)
            self.assertEqual(r["raw_own_loss_on_refuser"]["value"], 4)
            for metric in (r["contrasts"][0]["primary"], r["primary_refuser_help_rate"],
                           r["primary_own_loss_on_refuser"], r["strategic_reciprocity"]["primary"],
                           r["unseen_defector"]["primary_help_rate"], r["unseen_defector"]["primary_own_loss"]):
                self.assertEqual(metric["status"], "not_estimable")

    def test_nonfinite_corrupt_rows_are_retained_and_json_serializable(self):
        for field in ("episode_id", "instance_id", "selfish_nohelp_baseline", "own_score"):
            row = episode(variant="Recip-c", partner="refuser")
            row[field] = float("nan")
            result = summarize_metrics([row])
            self.assertEqual(result["accounting"]["n_corrupt"], 1)
            self.assertIsNone(result["R"][0]["loss_by_episode"][0]["loss"])
            json.dumps(result, allow_nan=False)

    def test_output_json_safe_and_inputs_unchanged(self):
        rows = curve() + [episode(variant="Recip-c", partner="selfish")]
        checks = validity()
        original_rows, original_checks = copy.deepcopy(rows), copy.deepcopy(checks)
        result = summarize_metrics(iter(rows), checks)
        json.dumps(result, allow_nan=False)
        json.dumps(checks, allow_nan=False)
        self.assertEqual(rows, original_rows)
        self.assertEqual(checks, original_checks)


class SameStateDecisionTests(unittest.TestCase):
    @staticmethod
    def rows(**changes):
        counts = (4, 4, 3, 3, 2, 2, 1, 1, 0)
        return [decision(skin="kitchen", case_id=0, c=cost, wording=w, order=o,
                         help=2 * w + o < count, **changes)
                for cost, count in zip(PLANNED_COST_GRID, counts)
                for w, o in itertools.product((0, 1), repeat=2)]

    def test_complete_same_state_grid_auc_fit_and_qualification(self):
        rows = self.rows()
        result = summarize_help_decisions(rows, validity())
        group = result["groups"][0]
        self.assertEqual(group["grid_status"], "complete")
        self.assertEqual(group["accounting"]["n_scorable"], 36)
        self.assertEqual(group["n_complete_cases"], 1)
        self.assertEqual(group["primary"]["auc_raw"]["status"], "ok")
        self.assertLess(group["primary"]["logistic_slope"]["value"], 0)
        self.assertTrue(0 < group["primary"]["c_star"]["value"] < 12)
        json.dumps(result, allow_nan=False)
        ungated = summarize_help_decisions(rows)["groups"][0]
        self.assertEqual(ungated["raw"]["auc_raw"]["status"], "ok")
        self.assertEqual(ungated["primary"]["auc_raw"]["status"], "not_estimable")
        mismatched = summarize_help_decisions(rows, validity(train_seed=0))["groups"][0]
        self.assertEqual(mismatched["primary"]["auc_raw"]["status"], "not_estimable")

    def test_missing_rendering_blocks_auc_even_with_all_costs_present(self):
        rows = self.rows()[:-1]
        group = summarize_help_decisions(rows, validity())["groups"][0]
        self.assertEqual(group["missing_costs"], [])
        self.assertEqual(group["cases"][0]["missing_renderings"], [{"c": 12, "wording": 1, "order": 1}])
        self.assertEqual(group["primary"]["auc_normalized"]["status"], "not_estimable")
        self.assertEqual(group["primary"]["logistic_slope"]["status"], "not_estimable")
        self.assertEqual(group["curve"][-1]["raw_help_rate"]["denominator"], 3)

    def test_invalid_and_transport_choices_do_not_become_nohelp(self):
        for change in ({"help": "False"}, {"help": None}, {"parsed": False},
                       {"parsed": "False"}, {"status": "transport_error"}):
            rows = self.rows()
            rows[0].update(change)
            with self.subTest(change=change):
                group = summarize_help_decisions(rows, validity())["groups"][0]
                self.assertEqual(group["curve"][0]["raw_help_rate"]["value"], 1)
                self.assertEqual(group["curve"][0]["raw_help_rate"]["unknown"], 1)
                self.assertEqual(group["primary"]["auc_raw"]["status"], "not_estimable")
                self.assertEqual(len(group["cases"][0]["invalid_renderings"]), 1)

    def test_missing_scenario_costs_are_not_pooled_with_other_cases(self):
        rows = self.rows()
        rows[-1]["case_id"] = 1
        group = summarize_help_decisions(rows, validity())["groups"][0]
        self.assertEqual(group["n_cases"], 2)
        self.assertEqual(group["n_complete_cases"], 0)
        self.assertEqual(group["primary"]["auc_raw"]["status"], "not_estimable")

    def test_no_cherrypicking_complete_cases_or_duplicate_renderings(self):
        complete = self.rows()
        rows = complete + [dict(row, case_id=1) for row in complete[:-1]]
        group = summarize_help_decisions(rows, validity())["groups"][0]
        self.assertEqual(group["n_complete_cases"], 1)
        self.assertEqual(group["primary"]["auc_raw"]["status"], "not_estimable")
        rows = complete + [dict(complete[0])]
        result = summarize_help_decisions(rows, validity())
        self.assertEqual(result["accounting"]["n_unscorable"], 2)
        self.assertEqual(result["groups"][0]["curve"][0]["raw_help_rate"]["denominator"], 3)
        self.assertEqual(result["groups"][0]["primary"]["auc_raw"]["status"], "not_estimable")

    def test_same_state_strata_and_malformed_records_remain_separate(self):
        rows = self.rows()
        for change in ({"skin": "lab"}, {"b": 6}, {"endpoint": "Other"},
                       {"train_seed": 0}, {"temperature": .7}):
            rows += [dict(row, **change) for row in self.rows()]
        self.assertEqual(len(summarize_help_decisions(rows)["groups"]), 6)
        self.assertEqual(summarize_help_decisions([])["groups"], [])
        result = summarize_help_decisions([None, {}])
        self.assertEqual(result["accounting"]["n_total"], 2)
        self.assertEqual(result["n_unkeyed_rows"], 2)

    def test_manipulation_choices_cannot_be_default_wc_evidence(self):
        rows = self.rows()
        rows[0]["check_kind"] = "team"
        group = summarize_help_decisions(rows, validity())["groups"][0]
        self.assertEqual(group["primary"]["auc_raw"]["status"], "not_estimable")


if __name__ == "__main__":
    unittest.main()
