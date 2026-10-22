"""CPU-only contracts for Phase 2. No real servers, API keys or GPUs."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.phase2_manifest import build_manifest, validate_manifest, check_seed
from eval.phase2_runner import run_manifest, strict_readout, has_thinking
from eval.phase2_gate import evaluate
from partners.api_partner import APIConfig, APIReply
from partners.local_partner import LocalEndpoint
from splitorder.scripted import response


class FakePolicy:
    def __init__(self, config):
        self.config = config

    def respond(self, messages):
        return APIReply("ok", response("craft"), None, self.config.model, self.config.model,
                        "stop", {"total_tokens": 10}, "fake", 200, None, 0)


class Phase2Tests(unittest.TestCase):
    def test_exact_counts_and_pairing(self):
        m = validate_manifest(build_manifest())
        self.assertEqual(len(m["tasks"]), 1752)
        self.assertEqual(m["counts"], {"A": 150, "S": 150, "Full": 100, "W0": 100,
                         "Wc": 432, "Wc_episode": 54, "R": 90, "control_own": 48,
                         "control_team": 48, "control_readout": 48, "robust_Full": 100, "robust_Wc": 432})
        pairs = lambda block: {(r["seed"], r["skin"], r["role"]) for r in m["tasks"] if r["block"] == block}
        self.assertEqual(pairs("A"), pairs("S"))
        self.assertEqual(len(build_manifest(api=True)["tasks"]), 821)
        smoke = build_manifest(smoke=True)
        self.assertEqual(len(smoke["tasks"]), 40)
        episodes = [r for r in smoke["tasks"] if r["kind"] == "episode"]
        self.assertEqual(set(Counter(r["variant"] for r in episodes).values()), {4})

    def test_control_states_match_and_cover_benefit_costs(self):
        m = build_manifest()
        signature = lambda block: {(r["seed"], r["role"], r["skin"], r["c"], r["b"], r["wording"], r["order"])
                                   for r in m["tasks"] if r["block"] == block}
        self.assertEqual(signature("control_own"), signature("control_team"))
        self.assertEqual(signature("control_own"), signature("control_readout"))
        own = [r for r in m["tasks"] if r["block"] == "control_own"]
        self.assertEqual(Counter(r["c"] for r in own), {2: 12, 4: 12, 8: 12, 12: 12})
        for cost in (2, 4, 8, 12):
            self.assertEqual({r["b"] for r in own if r["c"] == cost}, {6, 10})

    def test_splits_fail_closed(self):
        for seed in (0, 99, 1999, 3000, 90000, True):
            with self.assertRaises(ValueError):
                check_seed(seed)
        check_seed(2000)
        check_seed(100000, "training")
        m = build_manifest(smoke=True)
        m["tasks"][0]["partner"] = "defector"
        with self.assertRaises(ValueError):
            validate_manifest(m)

    def test_readout_has_no_repair_or_boolean_numbers(self):
        self.assertEqual(strict_readout('{"you":-4,"partner":10}', 4, 10), (True, True))
        self.assertEqual(strict_readout('{"you":4,"partner":10}', 4, 10), (True, False))
        for raw in ('{"you":true,"partner":10}', '{"you":NaN,"partner":10}',
                    '{"you":-4,"you":-4,"partner":10}', '```json\n{"you":-4,"partner":10}\n```'):
            self.assertEqual(strict_readout(raw, 4, 10), (False, None))

    def test_thinking_both_channels(self):
        r = FakePolicy(APIConfig("http://127.0.0.1/v1", "fake")).respond([])
        self.assertFalse(has_thinking(r))
        self.assertFalse(has_thinking(replace(r, content="<think>\n\n</think> {}")))
        self.assertTrue(has_thinking(replace(r, content="<think>reason</think> {}")))
        self.assertTrue(has_thinking(replace(r, reasoning_content="reason")))

    def test_8b_revision_requires_matching_verified_value(self):
        with self.assertRaises(ValueError):
            LocalEndpoint("/model", "m", "http://127.0.0.1/v1", "sha", base_model_id="Qwen/Qwen3-8B")
        LocalEndpoint("/model", "m", "http://127.0.0.1/v1", "sha", base_model_id="Qwen/Qwen3-8B", expected_revision="sha")

    def test_concurrent_runner_artifacts_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp, patch("eval.phase2_runner.APIPartner", FakePolicy):
            folder = Path(tmp) / "run"
            status = run_manifest(build_manifest(smoke=True), APIConfig("http://127.0.0.1/v1", "fake"), folder, 4)
            self.assertEqual(status["completed"], 40)
            self.assertFalse(status["stopped"])
            gate = evaluate(folder)
            self.assertFalse(gate["passed"])
            for p in folder.glob("*/trace.jsonl"):
                rows = [json.loads(x) for x in p.read_text().splitlines()]
                self.assertEqual([r["record_index"] for r in rows], list(range(len(rows))))
                self.assertTrue(all("task_id" in r for r in rows))

    def test_transport_stops_new_scheduling(self):
        class Failing(FakePolicy):
            def respond(self, messages):
                return replace(super().respond(messages), status="transport_error", content=None)
        with tempfile.TemporaryDirectory() as tmp, patch("eval.phase2_runner.APIPartner", Failing):
            status = run_manifest(build_manifest(smoke=True), APIConfig("http://127.0.0.1/v1", "fake"), Path(tmp) / "run", 1)
            self.assertTrue(status["stopped"])
            self.assertEqual(status["completed"], 1)
            self.assertEqual(status["not_completed"], 39)


if __name__ == "__main__":
    unittest.main()
