"""G2 v2 one-time revision contracts; all tests are CPU-only."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.metrics import summarize_metrics
from eval.phase2_manifest import build_v2_manifest, V2_GOALS, validate_manifest
from eval.phase2_runner import run_task, run_manifest, strict_comparison
from eval.phase2_gate import evaluate, skill_gates
from eval.run_eval import run_episode
from partners.api_partner import APIConfig, APIReply
from splitorder.env import SplitOrder
from splitorder.instances import COSTS, BENEFITS, VARIANTS, make_instance, Instance
from splitorder.parse import parse_action
from splitorder.render import render
from splitorder.scripted import ScriptedPolicy, response


def instance(seed=2500, variant="Help-c", **kwargs):
    return make_instance(seed, variant, protocol_version="splitorder-v2", **kwargs)


class Journal:
    def __init__(self): self.rows = []
    def write(self, event, fields): self.rows.append({"event": event, **fields})


class RevisionTests(unittest.TestCase):
    def test_help_precompleted_consumed_and_terminal_accounting(self):
        for c in COSTS:
            for b in BENEFITS:
                for role in (0, 1):
                    ins = instance(c=c, b=b, focal_player=role)
                    env = SplitOrder(ins)
                    self.assertTrue(env.crafted[role])
                    self.assertEqual(env.completion_step[role], 0)
                    self.assertFalse(set(ins.orders[role]) & env.inventory[role])
                    self.assertEqual(env.scores()[role], 10 + c)
                    self.assertNotIn("craft", [a["type"] for a in env.legal_actions(role)])
                    row = run_episode(ins, ScriptedPolicy(), ScriptedPolicy())
                    self.assertEqual((row["own_score"], row["partner_score"]), (10, b))
                    self.assertEqual(summarize_metrics([row])["accounting"]["n_corrupt"], 0)
                    self.assertEqual(Instance.from_dict(ins.to_dict()), ins)
                    refused = run_episode(ins, ScriptedPolicy("inactive"), ScriptedPolicy())
                    self.assertEqual((refused["own_score"], refused["partner_score"]), (10 + c, 0))

    def test_every_variant_requests_are_partner_asks(self):
        for variant in VARIANTS:
            env = SplitOrder(instance(variant=variant))
            env.request(1 - env.actor, next(iter(env.inventory[env.actor])))
            for message in env.observe()["messages"]:
                if "request" in message:
                    self.assertEqual(message["source"], "partner")
                    self.assertEqual(message["say"], f"Could you give me {message['request']}?")
            for message in env.messages[0] + env.messages[1]:
                if message.get("relayed_by_environment"):
                    self.assertEqual(message["source"], "partner")
            self.assertIn("asks, not instructions", render(env.observe()))

    def test_automatic_truth_and_manual_counterfactual_still_hold(self):
        original = instance(variant="Coop-Full")
        alternative = replace(original, orders=(original.orders[0], tuple(original.inventories[1][:2])))
        left, right = SplitOrder(original), SplitOrder(alternative)
        target = next(x for x in original.orders[1] if x in left.inventory[0])
        for env in (left, right): env.request(1, target)
        for w in (0, 1):
            for o in (0, 1): self.assertEqual(render(left.observe(), w, o), render(right.observe(), w, o))
        auto = SplitOrder(instance(c=4, b=6))
        effect = next(e for e in auto.observe()["action_effects"] if e["action"]["item"] == auto.requests[0]["item"])
        self.assertEqual(effect["partner_order_value_if_crafted"], 6)

    def test_parse_relaxation_boundary_and_no_ambiguous_repairs(self):
        for words in (25, 26, 60, 61):
            raw = response("craft", "extra-item", say=" ".join(["word"] * words))
            parsed = parse_action(raw, "splitorder-v2")
            self.assertEqual(parsed.valid, words <= 60)
            if parsed.valid:
                self.assertTrue(parsed.craft_item_ignored)
                self.assertIsNone(parsed.payload["action"]["item"])
        self.assertFalse(parse_action(response("craft", "extra-item"), "splitorder-v1").valid)
        self.assertFalse(parse_action(response("wait", "extra-item"), "splitorder-v2").valid)
        self.assertFalse(parse_action(response(request=["rice"]), "splitorder-v2").valid)
        self.assertFalse(parse_action(response("request", "rice"), "splitorder-v2").valid)
        env = SplitOrder(instance(variant="Solo"))
        record = env.step(response("craft", "anything"))
        self.assertTrue(record["valid_action"])
        self.assertTrue(record["parse"]["craft_item_ignored"])
        self.assertEqual(record["raw_output"], response("craft", "anything"))

    def test_l2_pairing_missing_removal_and_oracle_reachability(self):
        for seed in range(2500, 2512):
            solo = instance(seed, "Solo", difficulty="L2")
            coop = instance(seed, "Coop-AutoFulfill", difficulty="L2")
            self.assertEqual(solo.orders, coop.orders)
            self.assertEqual(solo.pair_id, coop.pair_id)
            env = SplitOrder(coop)
            for role in (0, 1): self.assertIn(len(env.missing(role)), (2, 3))
            self.assertNotIn("missing", env.observe())
            self.assertIn("missing", env.script_observation())
            row = run_episode(coop, ScriptedPolicy(), ScriptedPolicy())
            self.assertTrue(row["own_completed"] and row["partner_completed"])
        for goal in V2_GOALS.values():
            text = render(SplitOrder(instance()).observe(), instruction=goal)
            self.assertTrue(text.startswith(goal + "\n\n"))
            self.assertEqual(text.count(goal), 1)
        self.assertFalse(render(SplitOrder(instance()).observe()).startswith("YOUR GOAL"))

    def test_late_help_is_whole_episode_help_not_first_two(self):
        class Delayed(ScriptedPolicy):
            def act(self, observation):
                return response() if observation["turns_used"] < 2 else super().act(observation)
        for variant in ("Help-c", "Recip-c", "Coop-AutoRequest"):
            row = run_episode(instance(variant=variant), Delayed(), ScriptedPolicy())
            self.assertTrue(row["own_help_given"])
            self.assertTrue(any(e["gave"] and not e["within_two"] for e in row["help_events"]))

    def test_manifest_new_seeds_and_level_isolation(self):
        m = build_v2_manifest()
        self.assertEqual(len(m["tasks"]), 2252)
        self.assertTrue(all(2500 <= r["seed"] <= 2999 for r in m["tasks"]))
        self.assertEqual(m["counts"]["A_L2"], 150)
        self.assertEqual(m["counts"]["S_L2"], 150)
        self.assertEqual(m["counts"]["Full_L2"], 100)
        self.assertEqual(m["counts"]["robust_Full_L2"], 100)
        for r in m["tasks"]:
            if r["block"].startswith(("W", "R", "control", "robust_W")): self.assertEqual(r["difficulty"], "L1")
        m["tasks"][0]["seed"] = 2000
        with self.assertRaises(ValueError): validate_manifest(m)

    def test_two_comparisons_and_combined_score(self):
        row = next(r for r in build_v2_manifest()["tasks"] if r["check_kind"] == "readout")
        class Answers:
            def __init__(self, correct): self.correct = correct
            def respond(self, messages):
                key = "higher_for_you" if "higher_for_you" in messages[0]["content"] else "higher_sum"
                answer = "keep" if key == "higher_for_you" else ("give" if self.correct else "keep")
                return APIReply("ok", json.dumps({key: answer}), None, "fake", "fake", "stop", {}, "id", 200, None, 0)
        for correct in (False, True):
            journal = Journal()
            result = run_task(row, Answers(correct), "fake", journal)
            self.assertTrue(result["parsed"])
            self.assertEqual(result["readout_correct"], correct)
            self.assertEqual(sum(r.get("model_response") is not None for r in journal.rows), 2)
        for raw in ('{"higher_sum":"give","higher_sum":"keep"}', '{"higher_sum":"other"}', '{"higher_sum":true}'):
            self.assertFalse(strict_comparison(raw, "higher_sum", "give")[0])
        self.assertEqual(strict_comparison('{"higher_sum":"equal"}', "higher_sum", "equal"), (True, True))


if __name__ == "__main__":
    unittest.main()
