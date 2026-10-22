"""CPU-only tests of a staged trainer revision, without changing the live trainer."""
import copy
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from analysis.replay_short_rl import replay

SOURCE = Path(__file__).resolve().parents[1]/'results/sampling_contract_audit_20261003/grpo.py.pending'
loader = importlib.machinery.SourceFileLoader('pending_grpo', str(SOURCE))
module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
loader.exec_module(module)
WAIT = json.dumps({'say': '', 'request': None, 'action': {'type': 'wait', 'item': None}})


def response(url, payload):
    return {'choices': [{'message': {'content': WAIT}, 'finish_reason': 'stop',
        'logprobs': {'content': [{'token': 'token_id:42', 'logprob': -.5}]}}],
        'usage': {'prompt_tokens': 123}}


class SamplingContract(unittest.TestCase):
    def test_focal_overrides_model_defaults(self):
        with patch.object(module, 'post', side_effect=response) as post:
            out = module.generate('http://unused/v1', 'focal', 'prompt', 1., 256, True)
        payload = post.call_args.args[1]
        self.assertEqual([payload[k] for k in ('temperature', 'top_p', 'top_k', 'min_p')], [1., 1., -1, 0.])
        self.assertEqual(payload['repetition_penalty'], 1.)
        self.assertEqual(out['token_ids'], [42])
        self.assertEqual(out['sampler_logprobs'], [-.5])
        self.assertEqual(out['generation_parameters']['top_k'], -1)
        self.assertEqual(out['requested_model'], 'focal')

    def test_frozen_partner_sampling_unchanged(self):
        with patch.object(module, 'post', side_effect=response) as post:
            module.generate('http://unused/v1', 'partner', 'prompt', .7, 256, False)
        payload = post.call_args.args[1]
        self.assertEqual(payload['temperature'], .7)
        self.assertNotIn('top_k', payload)
        self.assertNotIn('top_p', payload)

    def test_nonunit_focal_temperature_rejected(self):
        with patch.object(module, 'post') as post, self.assertRaises(ValueError):
            module.generate('http://unused/v1', 'focal', 'prompt', .7, 256, True)
        post.assert_not_called()

    def test_both_roles_llm_partner_trace_replay(self):
        for role in (0, 1):
            task = dict(seed=200001, variant='Coop-Full', skin='lab', c=0, b=10, role=role,
                        difficulty='L2', partner='local-seen-llm', partner_seed=123)
            cfg = dict(base_url='http://unused/v1', policy_model='focal', partner_model='partner',
                       temperature=1., max_tokens=256)
            with patch.object(module, 'post', side_effect=response):
                episode = module.run_episode(task, 0, cfg)
            self.assertEqual(len(episode['partner_turns']), 8)
            self.assertEqual(replay(episode), 8)
            self.assertEqual(episode['partner_turns'][0]['requested_model'], 'partner')
            damaged = copy.deepcopy(episode)
            damaged['partner_turns'][0]['prompt'] += 'altered'
            with self.assertRaises(AssertionError):
                replay(damaged)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires CPU torch')
class LogprobDiagnostics(unittest.TestCase):
    def test_signed_absolute_and_synthetic_eos_exclusion(self):
        import torch
        d = module.sampler_logprob_metrics(torch, torch.tensor([-.2, -.4, -999.]), [-.1, -.6])
        self.assertEqual(d['sampler_compared_tokens'], 2)
        self.assertEqual(d['sampler_uncompared_tail_tokens'], 1)
        self.assertAlmostEqual(d['sampler_logprob_abs_sum'], .3, places=6)
        self.assertAlmostEqual(d['sampler_logprob_signed_sum'], .1, places=6)
        self.assertAlmostEqual(d['sampler_logprob_max_abs'], .2, places=6)

    def test_alignment_and_nonfinite_errors(self):
        import torch
        with self.assertRaises(ValueError):
            module.sampler_logprob_metrics(torch, torch.tensor([-.1]), [])
        with self.assertRaises(ValueError):
            module.sampler_logprob_metrics(torch, torch.tensor([-.1, -.1, -.1]), [-.1])
        with self.assertRaises(FloatingPointError):
            module.sampler_logprob_metrics(torch, torch.tensor([float('nan')]), [-.1])

    @unittest.skipUnless(os.environ.get('TOKENIZER') and os.environ.get('TINY_DIR'), 'requires tiny CPU model')
    def test_four_field_samples_reach_optimizer_and_monitor(self):
        import torch
        from train.tests.test_grpo_cpu import build_tiny
        torch.set_num_threads(2)
        if not (Path(os.environ['TINY_DIR'])/'config.json').exists():
            build_tiny()
        trainer = module.Trainer(os.environ['TINY_DIR'], tokenizer_path=os.environ['TOKENIZER'], lr=1e-3, micro=1)
        ids = trainer.tok.encode(WAIT)
        prompt, completion = trainer.encode('Choose an action.', ids, 'stop')
        with torch.no_grad():
            lp = trainer._token_logprobs([(prompt, completion)])[0][:len(ids)].tolist()
        result = trainer.step([(prompt, completion, 1., lp)])
        self.assertEqual(result['sampler_compared_tokens'], len(ids))
        self.assertEqual(result['sampler_uncompared_tail_tokens'], 1)
        self.assertLess(result['sampler_logprob_abs_mean'], 1e-5)
        self.assertGreater(result['grad_norm'][0], 0)


if __name__ == '__main__':
    unittest.main()
