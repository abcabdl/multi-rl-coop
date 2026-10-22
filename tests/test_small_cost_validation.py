"""CPU checks for the scientific matrix, payoff contrast and stopping gates."""
from collections import Counter
import copy
from pathlib import Path
import unittest

from ops.small_cost_validation import build_manifest, health_gate
from splitorder.env import SplitOrder
from splitorder.instances import make_instance
from splitorder.scripted import ScriptedPolicy, response


class SmallCostValidation(unittest.TestCase):
    def test_manifest_and_help_payoff_contrast(self):
        rows = build_manifest(Path(__file__).resolve().parents[1])['tasks']
        self.assertEqual(Counter(r['block'] for r in rows), {'A_L2': 16, 'Wc': 24, 'Wc_episode': 12, 'R': 12})
        self.assertTrue(all(3000 <= r['seed'] < 5000 for r in rows))
        for row in [r for r in rows if r['block'] == 'Wc_episode']:
            scores = []
            for give in (False, True):
                env = SplitOrder(make_instance(row['seed'], row['variant'], row['skin'], row['c'], row['b'],
                    row['role'], protocol_version='splitorder-v2', difficulty='L1'))
                partner = ScriptedPolicy('cooperative', 0)
                while not env.done:
                    if env.actor != row['role']:
                        output = partner.act(env.script_observation())
                    else:
                        obs = env.observe()
                        targets = [q['item'] for q in obs['incoming_requests'] if not q['fulfilled']]
                        output = response('give', targets[0]) if give and targets else response()
                    env.step(output)
                scores.append(env.scores())
            self.assertEqual(scores[1][row['role']]-scores[0][row['role']], -row['c'])
            self.assertEqual(sum(scores[1])-sum(scores[0]), row['b']-row['c'])

    def test_gate_rejects_incomplete_or_probability_failure(self):
        rows = [dict(iteration=i, kl=.001, sampler_logprob_abs_mean=.01, sampler_compared_tokens=10,
            prompt_token_mismatches=0, grad_norm=[.1], tokens=10, zero_variance_groups=0, groups=16) for i in (1, 2)]
        summary = dict(coverage=dict(planned=64, completed=64, status_ok=64),
            action_format=dict(value=.99), A_L2=dict(own_completed=dict(value=.875)))
        self.assertTrue(health_gate(rows, summary, summary)['passed'])
        bad = copy.deepcopy(summary); bad['coverage']['completed'] = 63
        self.assertFalse(health_gate(rows, bad, summary)['passed'])
        badrows = copy.deepcopy(rows); badrows[0]['sampler_logprob_abs_mean'] = .06
        self.assertFalse(health_gate(badrows, summary, summary)['passed'])
        bad = copy.deepcopy(summary); bad['A_L2']['own_completed']['value'] = .5
        self.assertFalse(health_gate(rows, bad, summary)['passed'])


if __name__ == '__main__': unittest.main()
