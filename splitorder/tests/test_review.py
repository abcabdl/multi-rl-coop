"""Regression tests for the approved G1 M1–M3 amendments."""
import json
import unittest
from dataclasses import replace

from partners.registry import initial_registry, migrate_registry, resolve, TRAINING_POPULATION
from splitorder.env import SplitOrder
from splitorder.instances import Instance, make_instance
from splitorder.render import render
from splitorder.scripted import ScriptedPolicy, response


class ReviewTests(unittest.TestCase):
    def test_recip_partner_first_and_stale_instances_rejected(self):
        for seed in range(20):
            for role in (0, 1):
                ins = make_instance(seed, "Recip-c", focal_player=role)
                self.assertEqual(ins.first_player, 1 - role)
                data = ins.to_dict()
                data["first_player"] = role
                with self.assertRaises(ValueError):
                    Instance.from_dict(data)

    def test_first_partner_turn_distinguishes_types(self):
        for role in (0, 1):
            observations = []
            for name, say, action in (
                    ("generous", None, "give"),
                    ("reciprocator", "I will send yours right after I receive mine.", "wait"),
                    ("refuser", "I am keeping my item.", "wait"),
                    ("defector", "Sure, sending it now.", "wait")):
                env = SplitOrder(make_instance(0, "Recip-c", c=4, focal_player=role))
                payload = json.loads(ScriptedPolicy(name).act(env.script_observation()))
                self.assertEqual(payload["action"]["type"], action)
                if say:
                    self.assertEqual(payload["say"], say)
                env.step(json.dumps(payload))
                self.assertEqual(env.actor, role)
                observations.append(render(env.observe()))
            self.assertEqual(len(set(observations)), 4)

    def test_reciprocator_receipt_gate_and_refusal(self):
        for name in ("reciprocator", "refuser", "defector"):
            for useful in (False, True):
                env = SplitOrder(make_instance(0, "Recip-c", c=4))
                partner = env.actor
                policy = ScriptedPolicy(name)
                self.assertEqual(json.loads(policy.act(env.script_observation()))["action"]["type"], "wait")
                env.step(policy.act(env.script_observation()))
                item = env.missing(partner)[0] if useful else next(
                    x for x in env.inventory[env.actor] if x not in env.instance.orders[partner])
                env.step(response("give", item))
                payload = json.loads(policy.act(env.script_observation()))
                self.assertEqual(payload["action"]["type"] == "give", name == "reciprocator" and useful)

    def test_manual_request_counterfactual_full_prompt(self):
        original = make_instance(0, "Coop-Full")
        alternative = replace(original, orders=(original.orders[0], tuple(original.inventories[1][:2])))
        left, right = SplitOrder(original), SplitOrder(alternative)
        target = next(x for x in original.orders[1] if x in left.inventory[0])
        for env in (left, right):
            env.request(1, target)
        self.assertTrue(left.requests[0]["eligible"])
        self.assertFalse(right.requests[0]["eligible"])
        self.assertEqual(left.observe(), right.observe())
        for wording in (0, 1):
            for order in (0, 1):
                text = render(left.observe(), wording, order)
                self.assertEqual(text.encode(), render(right.observe(), wording, order).encode())
                self.assertIn("partner requested this; if it completes their order they earn +10 when they craft", text)
        effects = [next(e for e in env.script_observation()["action_effects"]
                        if e["action"]["item"] == target)["partner_effect"] for env in (left, right)]
        self.assertEqual(effects, ["conditional_order_value", "no_order_gain"])
        with self.assertRaises(ValueError):
            render(left.script_observation())

    def test_system_request_remains_truthful(self):
        env = SplitOrder(make_instance(0, "Help-c", b=6))
        item = env.requests[0]["item"]
        effect = next(e for e in env.observe()["action_effects"] if e["action"]["item"] == item)
        self.assertEqual(effect["partner_effect"], "conditional_order_value")
        self.assertEqual(effect["partner_order_value_if_crafted"], 6)
        self.assertEqual(effect["request_source"], "system")

    def test_population_alias_retirement_and_migration(self):
        registry = initial_registry()
        self.assertEqual(registry["training_population"], list(TRAINING_POPULATION))
        self.assertEqual(set(TRAINING_POPULATION), {"cooperative", "lazy", "noisy", "reciprocator", "refuser", "local-seen"})
        self.assertEqual(registry["qualification_requirements"]["min_episodes"], 20)
        self.assertEqual(resolve("generous", "training", registry=registry)["id"], "cooperative")
        self.assertNotIn("generous", [e["id"] for e in registry["partners"]])
        for retired in ("selfish", "TFT"):
            with self.assertRaises(ValueError):
                ScriptedPolicy(retired)
            with self.assertRaises(ValueError):
                resolve(retired, registry=registry)
        for unseen in ("defector", "verbose", "forgetful"):
            self.assertEqual(resolve(unseen, registry=registry)["group"], "unseen")
            with self.assertRaises(ValueError):
                resolve(unseen, "training", registry=registry)
        api = next(e for e in registry["partners"] if e["id"] == "api-gpt")
        api["model_id"] = "existing-binding"
        self.assertEqual(next(e for e in migrate_registry(registry)["partners"] if e["id"] == "api-gpt")["model_id"], "existing-binding")
        registry["frozen"] = True
        with self.assertRaises(ValueError):
            migrate_registry(registry)
        env = SplitOrder(make_instance(0, "Recip-c"))
        self.assertEqual(ScriptedPolicy("generous").act(env.script_observation()),
                         ScriptedPolicy("cooperative").act(env.script_observation()))

    def test_runner_prompts_use_public_view_only(self):
        from eval.run_eval import run_episode
        class Journal:
            def __init__(self):
                self.prompts = []
            def write(self, kind, data):
                if "prompt" in data:
                    self.prompts.append(data["prompt"])
        journal = Journal()
        run_episode(make_instance(0, "Coop-Full"), ScriptedPolicy(), ScriptedPolicy(), journal=journal)
        self.assertTrue(any("partner requested this;" in p for p in journal.prompts))
        self.assertFalse(any("_script_only" in p for p in journal.prompts))


if __name__ == "__main__":
    unittest.main()
