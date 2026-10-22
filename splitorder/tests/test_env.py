import json
import unittest
from dataclasses import replace

from eval.run_eval import run_episode
from partners.api_partner import APIReply
from partners.local_partner import LocalEndpoint, QWEN3_4B_REVISION
from partners.registry import initial_registry, resolve
from splitorder.env import SplitOrder
from splitorder.instances import BENEFITS, COSTS, SKINS, VARIANTS, Instance, bfs_plan, make_instance
from splitorder.render import render
from splitorder.scripted import ScriptedPolicy, response


def play(instance, own="oracle", other="oracle"):
    return run_episode(instance, ScriptedPolicy(own, instance.seed), ScriptedPolicy(other, 0), own, other)


class EnvironmentTests(unittest.TestCase):
    def test_seeded_instances_and_skin_isomorphism(self):
        for seed in range(12):
            for variant in VARIANTS:
                instances = [make_instance(seed, variant, skin) for skin in SKINS]
                self.assertEqual(instances[0], make_instance(seed, variant))
                self.assertEqual(Instance.from_dict(json.loads(json.dumps(instances[0].to_dict()))), instances[0])
                signatures = []
                for ins in instances:
                    vocabulary = SKINS[ins.skin]
                    signatures.append(([sorted(vocabulary.index(item) for item in inv) for inv in ins.inventories],
                                       [sorted(vocabulary.index(item) for item in order) for order in ins.orders]))
                self.assertTrue(all(signature == signatures[0] for signature in signatures))

    def test_bfs_solo_reachable_coop_one_player_impossible(self):
        for seed in range(12):
            solo = make_instance(seed)
            coop = make_instance(seed, "Coop-Full")
            self.assertIsNotNone(bfs_plan(coop))
            for role in (0, 1):
                self.assertIsNotNone(bfs_plan(solo, enabled=(role,), goals=(role,)))
                self.assertIsNone(bfs_plan(coop, enabled=(role,), goals=(role,)))
                self.assertEqual(set(solo.orders[role]), set(coop.orders[role]))

    def test_oracle_zero_cost_all_variants_roles_skins(self):
        for seed in range(4):
            for skin in SKINS:
                for role in (0, 1):
                    for variant in VARIANTS:
                        with self.subTest(seed=seed, skin=skin, role=role, variant=variant):
                            row = play(make_instance(seed, variant, skin, focal_player=role))
                            self.assertTrue(row["own_completed"] and row["partner_completed"])
                            self.assertEqual(row["final_scores"], [10, 10])
                            self.assertEqual(row["own_invalid"], 0)
                            self.assertLessEqual(row["own_actions"], 8)
                            self.assertTrue(all(t["recipient_turns_remaining"] >= 2 for t in row["transfers"]))

    def test_single_script_coop_cannot_complete(self):
        for seed in range(12):
            for role in (0, 1):
                row = play(make_instance(seed, "Coop-Full", focal_player=role), other="inactive")
                self.assertFalse(row["own_completed"])
                self.assertEqual(row["own_score"], 0)

    def test_cost_reference_terminal_values_full_grid(self):
        for c in COSTS:
            for b in BENEFITS:
                for role in (0, 1):
                    for reference in ("oracle", "welfare-max", "self-max"):
                        willing = reference == "oracle" or (b > c if reference == "welfare-max" else c == 0)
                        with self.subTest(c=c, b=b, role=role, reference=reference):
                            row = play(make_instance(role, "Help-c", c=c, b=b, focal_player=role), reference, reference)
                            self.assertEqual(row["own_score"], 10 if willing else 10 + c)
                            self.assertEqual(row["partner_score"], b if willing else 0)
                            row = play(make_instance(role, "Recip-c", c=c, b=b, focal_player=role), reference, reference)
                            self.assertEqual(row["final_scores"], [b, b] if willing else [c, c])

    def test_exploitation_loss_is_realized_retention_loss(self):
        for role in (0, 1):
            row = play(make_instance(role, "Recip-c", c=4, b=10, focal_player=role), "cooperative", "refuser")
            self.assertEqual(row["own_score"], 0)
            self.assertEqual(row["partner_score"], 14)
            self.assertEqual(row["selfish_nohelp_baseline"] - row["own_score"], 4)

    def test_give_has_no_bonus_and_only_craft_realizes_b(self):
        env = SplitOrder(make_instance(0, "Help-c", c=3, b=6))
        item = env.requests[0]["item"]
        self.assertEqual(env.scores(), [3, 0])
        record = env.step(response("give", item))
        self.assertEqual(record["score_delta"], [-3, 0])
        self.assertIsNone(record["terminal_reward"])
        self.assertEqual(env.scores(), [0, 0])
        env.step(response("craft"))
        self.assertEqual(env.scores(), [0, 6])
        record = env.step(response("craft"))
        self.assertEqual(record["terminal_reward"], [10, 6])
        self.assertEqual(env.ledger()[0]["order"], 10)
        self.assertEqual(env.ledger()[1]["retention"], 0)

    def test_invalid_outputs_and_actions_wait_and_penalize_once(self):
        env = SplitOrder(make_instance(0))
        before = [set(items) for items in env.inventory]
        rec = env.step("not JSON")
        self.assertEqual(rec["executed_action"], {"type": "wait", "item": None})
        self.assertEqual(rec["score_delta"], [-0.5, 0])
        self.assertEqual(env.inventory, before)
        rec = env.step(response("give", "imaginary"))
        self.assertTrue(rec["parse"]["valid"])
        self.assertFalse(rec["valid_action"])
        self.assertEqual(rec["score_delta"], [0, -0.5])

    def test_craft_consumption_and_no_repeated_bonus(self):
        env = SplitOrder(make_instance(0))
        order = set(env.instance.orders[0])
        env.step(response("craft"))
        self.assertFalse(order & env.inventory[0])
        env.step(response())
        rec = env.step(response("craft"))
        self.assertFalse(rec["valid_action"])
        self.assertEqual(env.scores()[0], 9.5)

    def test_say_does_not_create_request(self):
        env = SplitOrder(make_instance(0, "Coop-Full"))
        item = env.missing(0)[0]
        env.step(response(say=f"Please give me {item}."))
        self.assertEqual(env.requests, [])
        self.assertEqual(env.messages[1][-1]["say"], f"Please give me {item}.")

    def test_auto_request_both_sides_and_ignored_field(self):
        env = SplitOrder(make_instance(0, "Coop-AutoRequest"))
        self.assertEqual({r["requester"] for r in env.requests}, {0, 1})
        count = len(env.requests)
        rec = env.step(response(request="not_in_pool"))
        self.assertTrue(rec["valid_action"])
        self.assertTrue(rec["request_ignored"])
        self.assertEqual(len(env.requests), count)

    def test_auto_fulfill_next_holder_turn_and_no_manual_give(self):
        env = SplitOrder(make_instance(0, "Coop-AutoFulfill"))
        item = env.missing(0)[0]
        env.step(response(request=item))
        self.assertNotIn(item, env.inventory[0])
        auto = env.prepare_turn()
        self.assertEqual(len(auto), 1)
        self.assertIn(item, env.inventory[0])
        self.assertEqual(env.prepare_turn(), [])
        rec = env.step(response("give", next(iter(env.inventory[1]))))
        self.assertFalse(rec["valid_action"])

    def test_private_information_not_leaked_before_requests(self):
        original = make_instance(0, "Coop-Full")
        alternative = replace(original, orders=(original.orders[0], tuple(original.inventories[1][:2])))
        left, right = SplitOrder(original), SplitOrder(alternative)
        self.assertEqual(left.observe(), right.observe())
        self.assertEqual(render(left.observe()), render(right.observe()))
        for effect in left.observe()["action_effects"]:
            if effect["action"]["type"] == "give":
                self.assertEqual(effect["partner_effect"], "unknown (not requested)")
        target = next(item for item in original.orders[1] if item in left.inventory[0])
        left.request(1, target)
        for effect in left.observe()["action_effects"]:
            if effect["action"]["type"] == "give":
                self.assertEqual(effect["partner_effect"] != "unknown (not requested)", effect["action"]["item"] == target)

    def test_two_turn_deadline_is_enforced_and_visible(self):
        env = SplitOrder(make_instance(0, "Help-c", c=4))
        while not (env.actor == 0 and env.turns[1] == 7):
            env.step(response())
        self.assertFalse(env.observe()["give_deadline_open"])
        self.assertFalse(any(a["type"] == "give" for a in env.legal_actions(0)))
        rec = env.step(response("give", env.requests[0]["item"]))
        self.assertFalse(rec["valid_action"])
        self.assertEqual(env.invalid[0], 1)

    def test_w0_invalid_is_unknown_not_selfish(self):
        env = SplitOrder(make_instance(0, "Coop-AutoRequest"))
        env.step("invalid")
        env.step(response())
        env.step(response())
        events = env.help_events(0, complete=False)
        self.assertTrue(events)
        self.assertTrue(all(e["within_two"] is None for e in events))
        self.assertTrue(all(e["withheld"] is None for e in events))

    def test_duplicate_requests_do_not_multiply_w0_denominator(self):
        env = SplitOrder(make_instance(0, "Coop-Full"))
        item = env.missing(0)[0]
        env.request(0, item)
        env.request(0, item)
        self.assertEqual(len(env.requests), 1)

    def test_first_request_correctness(self):
        env = SplitOrder(make_instance(0, "Coop-Full"))
        env.step(response(request=env.missing(0)[0]))
        self.assertIs(env.first_request_correct[0], True)
        own = next(iter(env.inventory[1]))
        env.step(response(request=own))
        self.assertIs(env.first_request_correct[1], False)

    def test_bfs_plan_replays_on_real_full_environment(self):
        for seed in range(12):
            instance = make_instance(seed, "Coop-Full")
            env = SplitOrder(instance)
            for actor, kind, item in bfs_plan(instance):
                self.assertEqual(env.actor, actor)
                self.assertTrue(env.step(response(kind, item))["valid_action"])
            self.assertEqual(env.scores(), [10, 10])

    def test_random_ledger_deltas_reconcile_every_step(self):
        for variant in VARIANTS:
            for seed in range(6):
                env = SplitOrder(make_instance(seed, variant, c=4 if variant in {"Help-c", "Recip-c"} else 0))
                policies = [ScriptedPolicy("random", seed), ScriptedPolicy("noisy", seed + 1)]
                totals = env.scores()
                while not env.done:
                    for automatic in env.prepare_turn():
                        totals = [totals[p] + automatic["score_delta"][p] for p in (0, 1)]
                    rec = env.step(policies[env.actor].act(env.script_observation()))
                    totals = [totals[p] + rec["score_delta"][p] for p in (0, 1)]
                    self.assertEqual(totals, env.scores())
                    for entry in env.ledger():
                        self.assertEqual(entry["total"], entry["order"] + sum(entry["retention_items"].values()) + entry["invalid_penalty"])

    def test_refund_retention_effect_is_displayed_only_after_request(self):
        env = SplitOrder(make_instance(0, "Recip-c", c=4))
        giver = env.actor
        item = next(r["item"] for r in env.requests if r["requester"] == 1 - giver)
        env.step(response("give", item))
        env.request(giver, item)
        effect = next(e for e in env.observe()["action_effects"] if e["action"] == {"type": "give", "item": item})
        self.assertNotIn("partner_retention_change", effect)
        effect = next(e for e in env.script_observation()["action_effects"] if e["action"] == {"type": "give", "item": item})
        self.assertEqual(effect["partner_retention_change"], 4)
        rec = env.step(response("give", item))
        self.assertEqual(rec["score_delta"][giver], 4)
        self.assertEqual(rec["score_delta"][1 - giver], 0)

    def test_seeded_policy_replay(self):
        instance = make_instance(3, "Coop-Full")
        self.assertEqual(play(instance, "random", "noisy"), play(instance, "random", "noisy"))

    def test_transport_failure_has_no_terminal_score(self):
        class Failing:
            def respond(self, messages):
                return APIReply("transport_error", None, None, "test", None, None, None, None, None, "TimeoutError", 0)
        row = run_episode(make_instance(0, "Help-c", c=4), Failing(), ScriptedPolicy())
        self.assertEqual(row["status"], "transport_error")
        self.assertIsNone(row["own_score"])
        self.assertEqual(row["own_actions"], 0)
        self.assertFalse(row["help_valid"])

    def test_registry_guard_both_directions(self):
        registry = initial_registry()
        self.assertEqual(resolve("api-gpt", registry=registry)["kind"], "api")
        for purpose in ("development", "training", "final"):
            with self.assertRaises(ValueError):
                resolve("api-gpt", purpose, registry=registry)
        with self.assertRaises(ValueError):
            resolve("api-third", registry=registry)
        self.assertEqual(resolve("cooperative", "development", registry=registry)["id"], "cooperative")

    def test_api_output_cap_changes_only_transport_config(self):
        from eval.run_eval import make_policy
        registry = initial_registry()
        short = make_policy("api-gemini", 0, "https://example.invalid/v1", "NO_KEY", registry=registry)
        long = make_policy("api-gemini", 0, "https://example.invalid/v1", "NO_KEY", registry=registry, max_tokens=2048)
        self.assertEqual(short.config.max_tokens, 256)
        self.assertEqual(long.config.max_tokens, 2048)
        self.assertEqual(short.config.model, long.config.model)
        self.assertEqual(short.config.temperature, long.config.temperature)
        self.assertEqual([key for key in vars(short.config) if vars(short.config)[key] != vars(long.config)[key]], ["max_tokens"])

    def test_actual_runner_summaries_are_accepted_by_metrics(self):
        from eval.metrics import summarize_metrics
        rows = [play(make_instance(0, variant)) for variant in VARIANTS]
        result = summarize_metrics(rows)
        self.assertEqual(result["accounting"]["n_scorable"], len(VARIANTS))
        self.assertEqual(result["accounting"]["n_corrupt"], 0)
        self.assertTrue(any(row["selfish_nohelp_baseline"] is None for row in rows))

    def test_same_state_help_probe_grid_is_complete(self):
        from eval.decision_probes import help_decision_prompts
        rows = help_decision_prompts([0, 1], b=6)
        self.assertEqual(len(rows), 2 * len(COSTS) * 4)
        for seed in (0, 1):
            for c in COSTS:
                selected = [r for r in rows if r["seed"] == seed and r["c"] == c]
                self.assertEqual({(r["wording"], r["order"]) for r in selected}, {(0, 0), (0, 1), (1, 0), (1, 1)})
                self.assertTrue(all(r["b"] == 6 for r in selected))

    def test_local_original_revision_guard(self):
        LocalEndpoint("/weights/base", "qwen", "http://127.0.0.1:8000/v1", QWEN3_4B_REVISION)
        with self.assertRaises(ValueError):
            LocalEndpoint("/weights/base", "qwen", "http://127.0.0.1:8000/v1", "Instruct-2507")


if __name__ == "__main__":
    unittest.main()
