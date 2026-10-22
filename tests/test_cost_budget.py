"""Verify immutable resume copies and coverage of intermediate update failures."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from ops.cost_budget_check import clone_run
from ops.cost_budget_gate import health_gate


class CostBudget(unittest.TestCase):
    def test_clone_is_independent_and_preserves_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); old = root/'old/run'; new = root/'new/run'
            (old/'adapters/it0002').mkdir(parents=True)
            (old/'adapters/it0002/optimizer.pt').write_bytes(b'optimizer state fixture')
            (old/'training_contract.json').write_bytes(b'contract fixture')
            cert = {'preserved_prior_run_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in old.rglob('*') if p.is_file()}}
            clone_run(old, new, root, cert)
            self.assertEqual((new/'adapters/it0002/optimizer.pt').read_bytes(), b'optimizer state fixture')
            (new/'adapters/it0002/optimizer.pt').write_bytes(b'new state')
            self.assertEqual((old/'adapters/it0002/optimizer.pt').read_bytes(), b'optimizer state fixture')
            with self.assertRaises(AssertionError): clone_run(old, new, root, cert)

    def test_gate_checks_every_update_and_exact_target(self):
        rows = [dict(iteration=i, kl=.001, sampler_logprob_abs_mean=.01, sampler_compared_tokens=10,
            prompt_token_mismatches=0, grad_norm=[.1], tokens=10, zero_variance_groups=0, groups=16) for i in range(1, 11)]
        s = dict(coverage=dict(planned=64, completed=64, status_ok=64),
            action_format=dict(value=.99), A_L2=dict(own_completed=dict(value=.875)))
        self.assertTrue(health_gate(rows, s, s)['passed'])
        self.assertFalse(health_gate(rows[:2], s, s)['passed'])
        bad = copy.deepcopy(rows); bad[4]['kl'] = .6
        self.assertFalse(health_gate(bad, s, s)['passed'])


if __name__ == '__main__': unittest.main()
