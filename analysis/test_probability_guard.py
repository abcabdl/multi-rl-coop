"""CPU tests that the staged probability gate blocks optimizer mutation."""
import importlib.machinery
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

SOURCE=Path(__file__).resolve().parents[1]/'results/probability_guard_staging_20261004/grpo.py.pending'
loader=importlib.machinery.SourceFileLoader('guarded_grpo',str(SOURCE))
module=importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name,loader))
loader.exec_module(module)


def fake_trainer():
    t=module.Trainer.__new__(module.Trainer)
    t.torch=torch;t.micro=1;t.kl_beta=.01;t.clip=.2
    p=torch.nn.Parameter(torch.tensor(0.));t.params=[p]
    t.opt=torch.optim.SGD(t.params,lr=.1)
    def probs(batch,adapter=True):
        return [(p-1.).expand(len(c)) if adapter else torch.full((len(c),),-1.) for _,c in batch]
    t._token_logprobs=probs
    return t,p


class Guard(unittest.TestCase):
    def test_good_agreement_applies_update(self):
        t,p=fake_trainer();r=t.step([([1],[2],1.,[-1.])])
        self.assertGreater(float(p),0);self.assertEqual(r['sampler_compared_tokens'],1)

    def test_bad_agreement_does_not_apply_update(self):
        t,p=fake_trainer()
        with patch.object(t.opt,'step',wraps=t.opt.step) as step:
            with self.assertRaisesRegex(RuntimeError,'before optimizer update'):
                t.step([([1],[2],1.,[-21.])])
            step.assert_not_called()
        self.assertEqual(float(p),0.)

    def test_mixed_coverage_does_not_apply_update(self):
        t,p=fake_trainer()
        with patch.object(t.opt,'step',wraps=t.opt.step) as step:
            with self.assertRaisesRegex(ValueError,'mixed samples'):
                t.step([([1],[2],1.,[-1.]),([1],[2],1.)])
            step.assert_not_called()
        self.assertEqual(float(p),0.)

    def test_empty_coverage(self):
        with self.assertRaises(RuntimeError):
            module.require_sampler_agreement(dict(sampler_compared_tokens=0,sampler_logprob_abs_sum=0.))

    def test_nonfinite(self):
        for value in (float('nan'),float('inf')):
            with self.assertRaises(RuntimeError):
                module.require_sampler_agreement(dict(sampler_compared_tokens=1,sampler_logprob_abs_sum=value))

    def test_frozen_threshold(self):
        module.require_sampler_agreement(dict(sampler_compared_tokens=1,sampler_logprob_abs_sum=.05))
        with self.assertRaises(RuntimeError):
            module.require_sampler_agreement(dict(sampler_compared_tokens=1,sampler_logprob_abs_sum=.050001))

    def test_actual_incident_statistics_fail(self):
        with self.assertRaises(RuntimeError):
            module.require_sampler_agreement(dict(sampler_compared_tokens=19972,sampler_logprob_abs_sum=3314.8505418673158))


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main()
