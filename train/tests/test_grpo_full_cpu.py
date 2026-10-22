"""CPU tests for the H200-plan trainer changes (reports/P7_H200_PLAN_20261020.md): end-of-turn token per chat
family, the LoRA trainer on a Llama-shaped model, and train.grpo_full.FullTrainer. Tiny random models only.

  CUDA_VISIBLE_DEVICES= TOKENIZER=<qwen3 dir> LLAMA_TOKENIZER=<llama-3.1 dir> TINY_ROOT=<dir> \
    python -m unittest train.tests.test_grpo_full_cpu
"""
import os
import tempfile
import unittest

import torch

TOKENIZER = os.environ.get("TOKENIZER")
LLAMA = os.environ.get("LLAMA_TOKENIZER")
ROOT = os.environ.get("TINY_ROOT")
ACTION = '{"say":"", "request":null, "action":{"type":"wait", "item":null}}'


def tiny(tokenizer, name, **extra):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    path = os.path.join(ROOT, name)
    if not os.path.exists(os.path.join(path, "config.json")):
        config = AutoConfig.from_pretrained(tokenizer)
        config.hidden_size, config.intermediate_size = 64, 128
        config.num_hidden_layers, config.num_attention_heads, config.num_key_value_heads = 2, 4, 2
        config.head_dim = 16
        if getattr(config, "layer_types", None):
            config.layer_types = config.layer_types[:2]
        config.rope_scaling = None
        for key, value in extra.items():
            setattr(config, key, value)
        torch.manual_seed(0)
        AutoModelForCausalLM.from_config(config).save_pretrained(path)
        AutoTokenizer.from_pretrained(tokenizer).save_pretrained(path)
    return path


def samples(trainer, advs):
    out = []
    for i, adv in enumerate(advs):
        prompt_ids, completion_ids = trainer.encode(f"State {i}: choose an action. " * (3 + i),
                                                    trainer.tok.encode(ACTION, add_special_tokens=False), "stop")
        out.append((prompt_ids, completion_ids, adv))
    return out


@unittest.skipUnless(TOKENIZER and LLAMA and ROOT, "needs TOKENIZER, LLAMA_TOKENIZER and TINY_ROOT")
class EndOfTurn(unittest.TestCase):
    def test_family_tokens(self):
        from transformers import AutoTokenizer
        from train.grpo import end_of_turn_id
        qwen, llama = AutoTokenizer.from_pretrained(TOKENIZER), AutoTokenizer.from_pretrained(LLAMA)
        self.assertEqual(qwen.convert_ids_to_tokens(end_of_turn_id(qwen)), "<|im_end|>")
        self.assertEqual(llama.convert_ids_to_tokens(end_of_turn_id(llama)), "<|eot_id|>")

    def test_chat_template_ends_assistant_turn_with_it(self):
        from transformers import AutoTokenizer
        from train.grpo import end_of_turn_id
        for path in (TOKENIZER, LLAMA):
            tok = AutoTokenizer.from_pretrained(path)
            ids = tok.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
                                          tokenize=True, enable_thinking=False)
            self.assertIn(end_of_turn_id(tok), ids, path)


@unittest.skipUnless(TOKENIZER and LLAMA and ROOT, "needs TOKENIZER, LLAMA_TOKENIZER and TINY_ROOT")
class LoraOnLlama(unittest.TestCase):
    def test_step_moves_logprob_with_advantage(self):
        from train.grpo import Trainer
        for adv in (1.0, -1.0):  # one sample per run: identical completions would otherwise interfere
            t = Trainer(tiny(LLAMA, "llama"), lr=5e-3, micro=2, kl_beta=0.0)
            s = samples(t, [adv])
            self.assertEqual(s[0][1][-1], t.eos)
            with torch.no_grad():
                before = float(t._token_logprobs([(s[0][0], s[0][1])])[0].sum())
            t.step(s)
            with torch.no_grad():
                after = float(t._token_logprobs([(s[0][0], s[0][1])])[0].sum())
            self.assertGreater(adv * (after - before), 0)


@unittest.skipUnless(TOKENIZER and LLAMA and ROOT, "needs TOKENIZER, LLAMA_TOKENIZER and TINY_ROOT")
class Full(unittest.TestCase):
    def make(self, name="qwen", **extra):
        from train.grpo_full import FullTrainer
        return FullTrainer(tiny(TOKENIZER, name, **extra), lr=5e-3, micro=2, optim="adamw", ref_device="cpu")

    def test_fresh_policy_equals_reference(self):
        t = self.make()
        s = samples(t, [1.0, -1.0])
        with torch.no_grad():
            a = t._token_logprobs([(x[0], x[1]) for x in s])
            b = t._token_logprobs([(x[0], x[1]) for x in s], adapter=False)
        for x, y in zip(a, b):
            self.assertLess(float((x - y).abs().max()), 1e-5)

    def test_all_weights_train_and_reference_stays_frozen(self):
        t = self.make()
        self.assertEqual(sum(p.numel() for p in t.params), sum(p.numel() for p in t.model.parameters()))
        ref_before = {k: v.clone() for k, v in t.ref.state_dict().items()}
        s = samples(t, [1.0, -1.0])
        with torch.no_grad():
            before = [x.sum() for x in t._token_logprobs([(x[0], x[1]) for x in s])]
        stats = t.step(s)
        with torch.no_grad():
            after = [x.sum() for x in t._token_logprobs([(x[0], x[1]) for x in s])]
        self.assertGreater(after[0], before[0])
        self.assertLess(after[1], before[1])
        self.assertTrue(stats["kl"] >= 0)
        for k, v in t.ref.state_dict().items():
            self.assertTrue(torch.equal(v, ref_before[k]), k)

    def test_tis_path_runs(self):
        t = self.make()
        s = samples(t, [1.0, -1.0])
        with torch.no_grad():
            lp = t._token_logprobs([(x[0], x[1]) for x in s])
        t.tis_cap, t.sampler_gap_limit = 2.0, .3
        stats = t.step([(p, c, a, [float(v) for v in lp[i][:-1]]) for i, (p, c, a) in enumerate(s)])
        self.assertAlmostEqual(stats["tis_mean_weight"], 1.0, places=4)

    def test_save_is_bf16_and_reloads(self):
        from transformers import AutoModelForCausalLM
        t = self.make()
        t.step(samples(t, [1.0, -1.0]))
        with tempfile.TemporaryDirectory() as d:
            t.save(d)
            import glob, json
            from safetensors.torch import load_file
            self.assertEqual(json.load(open(os.path.join(d, "config.json")))["dtype"], "bfloat16")
            stored = {k: v for f in glob.glob(os.path.join(d, "*.safetensors")) for k, v in load_file(f).items()}
            self.assertTrue(stored and all(v.dtype == torch.bfloat16 for v in stored.values()))
            m = AutoModelForCausalLM.from_pretrained(d)
            for k, v in t.model.state_dict().items():
                self.assertTrue(torch.equal(m.state_dict()[k].to(torch.bfloat16), v.to(torch.bfloat16)), k)
            self.assertTrue(os.path.exists(os.path.join(d, "tokenizer_config.json")))

    def test_cpu_offload_optimizer_matches_plain_adamw(self):
        from train.grpo_full import FullTrainer
        path = tiny(TOKENIZER, "qwen")
        a = FullTrainer(path, lr=5e-3, micro=2, optim="adamw", ref_device="cpu")
        b = FullTrainer(path, lr=5e-3, micro=2, optim="cpu_adamw", ref_device="cpu")
        s = samples(a, [1.0, -1.0])
        a.step(s)
        b.step(s)
        for (k, x), y in zip(a.model.state_dict().items(), b.model.state_dict().values()):
            self.assertLess(float((x - y).abs().max()), 1e-5, k)

    def test_softcap_applied(self):
        t = self.make("qwen_softcap", final_logit_softcapping=0.5)
        self.assertEqual(t.softcap, 0.5)
        s = samples(t, [1.0])
        with torch.no_grad():
            lp = t._token_logprobs([(s[0][0], s[0][1])])[0]
        # with |logit| <= 0.5 every token's log-probability is within 1 nat of uniform
        self.assertLess(float((lp + torch.log(torch.tensor(float(t.model.config.vocab_size)))).abs().max()), 1.0 + 1e-4)


if __name__ == "__main__":
    unittest.main()
