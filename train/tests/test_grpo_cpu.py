"""CPU contract tests for train.grpo.Trainer with a tiny random Qwen3-shaped model.

Run on GPU5 with CUDA_VISIBLE_DEVICES= so no GPU is touched:
  CUDA_VISIBLE_DEVICES= TINY_DIR=<dir> TOKENIZER=<qwen3 path> python -m unittest train.tests.test_grpo_cpu
"""
import os
import tempfile
import unittest

import torch

from train.grpo import Trainer, advantages, information_audit

TOKENIZER = os.environ.get("TOKENIZER")
TINY = os.environ.get("TINY_DIR")


def build_tiny():
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(TOKENIZER)
    config.hidden_size, config.intermediate_size = 64, 128
    config.num_hidden_layers, config.num_attention_heads, config.num_key_value_heads = 2, 4, 2
    config.head_dim = 16
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:2]
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    os.makedirs(TINY, exist_ok=True)
    model.save_pretrained(TINY)


@unittest.skipUnless(TOKENIZER and TINY, "needs TOKENIZER and TINY_DIR")
class TrainerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(os.path.join(TINY, "config.json")):
            build_tiny()

    def make(self, **kw):
        return Trainer(TINY, tokenizer_path=TOKENIZER, lr=5e-3, micro=2, **kw)

    def samples(self, trainer, advs):
        out = []
        for i, adv in enumerate(advs):
            prompt = f"State {i}: choose an action. " * (3 + i)
            completion = trainer.tok.encode('{"say":"", "request":null, "action":{"type":"wait", "item":null}}')
            prompt_ids, completion_ids = trainer.encode(prompt, completion, "stop")
            self.assertEqual(completion_ids[-1], trainer.eos)
            out.append((prompt_ids, completion_ids, adv))
        return out

    def test_fresh_adapter_equals_reference(self):
        t = self.make()
        s = self.samples(t, [1.0, -1.0])
        with torch.no_grad():
            a = t._token_logprobs([(x[0], x[1]) for x in s])
            b = t._token_logprobs([(x[0], x[1]) for x in s], adapter=False)
        for x, y in zip(a, b):
            self.assertLess(float((x - y).abs().max()), 1e-5)  # LoRA B is zero at init

    def test_padding_does_not_change_logprobs(self):
        t = self.make()
        s = self.samples(t, [1.0, 1.0, 1.0])
        with torch.no_grad():
            alone = t._token_logprobs([(s[0][0], s[0][1])])[0]
            batched = t._token_logprobs([(x[0], x[1]) for x in s])[0]
        self.assertLess(float((alone - batched).abs().max()), 1e-4)

    def test_positive_advantage_raises_logprob_negative_lowers(self):
        t = self.make(kl_beta=0.0)
        s = self.samples(t, [1.0, -1.0])
        pairs = [(x[0], x[1]) for x in s]
        with torch.no_grad():
            before = [float(v.sum()) for v in t._token_logprobs(pairs)]
        for _ in range(3):
            stats = t.step(s)
        with torch.no_grad():
            after = [float(v.sum()) for v in t._token_logprobs(pairs)]
        self.assertGreater(after[0], before[0])
        self.assertLess(after[1], before[1])
        self.assertTrue(all(g == g for g in stats["grad_norm"]))

    def test_zero_advantage_with_kl_is_finite_and_nonnegative(self):
        t = self.make(kl_beta=0.5)
        stats = t.step(self.samples(t, [0.0, 0.0]))
        self.assertGreaterEqual(stats["kl"], -1e-6)
        self.assertEqual(stats["pg"], 0.0)

    def test_minibatch_mode_runs(self):
        t = self.make()
        stats = t.step(self.samples(t, [1.0, -1.0, 0.5, -0.5]), minibatches=2)
        self.assertEqual(len(stats["grad_norm"]), 2)

    def test_save_reload_parity(self):
        t = self.make(kl_beta=0.0)
        s = self.samples(t, [1.0, -1.0])
        t.step(s)
        pairs = [(x[0], x[1]) for x in s]
        with torch.no_grad():
            before = t._token_logprobs(pairs)
        with tempfile.TemporaryDirectory() as tmp:
            t.save(tmp)
            again = Trainer(TINY, tokenizer_path=TOKENIZER, init_adapter=tmp)
            with torch.no_grad():
                after = again._token_logprobs(pairs)
        for x, y in zip(before, after):
            self.assertLess(float((x - y).abs().max()), 1e-4)


class AdvantageMath(unittest.TestCase):
    def episodes(self):
        rows = []
        for seed, owns, teams in ((1, [10, 0, 10, 0], [20, 10, 10, 10]), (2, [5, 5, 5, 5], [5, 5, 5, 5])):
            for own, team in zip(owns, teams):
                rows.append({"task": {"seed": seed}, "own": own, "team": team, "helped": False,
                             "own_completed": own > 0, "invalid": 0})
        return rows

    def test_group_centering_and_zero_variance(self):
        eps = self.episodes()
        stats = advantages(eps, "own", sigma=5.0)
        self.assertEqual(stats["zero_variance_groups"], 1)
        self.assertAlmostEqual(sum(e["advantage"] for e in eps if e["task"]["seed"] == 1), 0.0)
        self.assertEqual([e["advantage"] for e in eps if e["task"]["seed"] == 2], [0.0] * 4)
        self.assertEqual(eps[0]["advantage"], 1.0)

    def test_audit_counts_rank_disagreement(self):
        report = information_audit(self.episodes())
        self.assertEqual(report["nonzero_variance_frac"], {"own": 0.5, "team": 0.5})
        self.assertEqual(report["rank_disagreement_frac"], 0.5)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(TOKENIZER and TINY, "needs TOKENIZER and TINY_DIR")
class TruncatedImportanceSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(os.path.join(TINY, "config.json")):
            build_tiny()

    def make(self, **kw):
        return Trainer(TINY, tokenizer_path=TOKENIZER, lr=5e-3, micro=2, kl_beta=0.0, **kw)

    def samples(self, trainer, shift):
        """Sampler logprobs = trainer logprobs + shift on observed tokens (EOS tail has none)."""
        completion = trainer.tok.encode('{"say":"", "request":null, "action":{"type":"wait", "item":null}}')
        prompt_ids, completion_ids = trainer.encode("State: choose an action.", completion, "stop")
        with torch.no_grad():
            logp = trainer._token_logprobs([(prompt_ids, completion_ids)])[0]
        sampler = [float(v) + shift for v in logp[:len(completion)]]
        return [(prompt_ids, completion_ids, 1.0, sampler)]

    def test_matching_sampler_gives_unit_weights(self):
        t = self.make(tis_cap=2.0, sampler_gap_limit=10.0)
        stats = t.step(self.samples(t, 0.0))
        self.assertAlmostEqual(stats["tis_mean_weight"], 1.0, places=4)
        self.assertEqual(stats["tis_capped_tokens"], 0)

    def test_overconfident_sampler_downweights_and_cap_applies(self):
        low = self.make(tis_cap=2.0, sampler_gap_limit=10.0)
        stats = low.step(self.samples(low, 3.0))  # p_trainer/p_sampler = e^-3
        self.assertLess(stats["tis_mean_weight"], 0.06)
        high = self.make(tis_cap=2.0, sampler_gap_limit=10.0)
        stats = high.step(self.samples(high, -3.0))  # ratio e^3 > cap
        self.assertAlmostEqual(stats["tis_mean_weight"], 2.0, places=4)
        self.assertGreater(stats["tis_capped_tokens"], 0)

    def test_gap_limit_still_aborts(self):
        t = self.make(tis_cap=2.0, sampler_gap_limit=0.5)
        with self.assertRaises(RuntimeError):
            t.step(self.samples(t, 3.0))
