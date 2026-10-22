import unittest
from collections import Counter
from dataclasses import replace
import threading
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import subprocess

from eval.phase2_manifest import build_pilot_dev_manifest
from eval.phase2_runner import CheckedPolicy
from partners.api_partner import APIReply
from splitorder.parse import parse_action
from ops.phase4_recovery import chunk_worker


class PilotManifestTests(unittest.TestCase):
    def test_complete_health_matrix_and_no_final_or_primary_help_tasks(self):
        manifest = build_pilot_dev_manifest()
        counts = Counter(t['block'] for t in manifest['tasks'])
        self.assertEqual(counts, {'A_L2': 50, 'S_L2': 50, 'Full_L2': 50,
                                 'control_own': 24, 'control_team': 24, 'control_readout': 24})
        self.assertTrue(all(3200 <= t['seed'] <= 3599 for t in manifest['tasks']))
        self.assertEqual({t['skin'] for t in manifest['tasks']}, {'kitchen', 'lab'})
        self.assertEqual(len({t['task_id'] for t in manifest['tasks']}), 222)
        self.assertEqual(manifest['nonthinking_text_policy'], 'strict_parse_as_output')
        for block in ('control_own', 'control_team', 'control_readout'):
            rows = [t for t in manifest['tasks'] if t['block'] == block]
            self.assertEqual(Counter((t['wording'], t['order']) for t in rows),
                             {(0, 0): 6, (0, 1): 6, (1, 0): 6, (1, 1): 6})

    def test_malformed_text_is_counted_but_real_transport_and_reasoning_stop(self):
        reply = APIReply('ok', '{"say":""}\n</think>\n{"say":""}', None, 'm', 'm', 'stop',
                         None, 'id', 200, None, 0.0)
        class Policy:
            def respond(self, messages):
                return self.reply
        policy = Policy()
        policy.reply = reply
        stop = threading.Event()
        checked = CheckedPolicy(policy, stop, True, text_markers_are_output=True)
        result = checked.respond([])
        self.assertEqual(result.status, 'ok')
        self.assertEqual(result.content, reply.content)
        self.assertFalse(stop.is_set())
        self.assertFalse(parse_action(result.content, 'splitorder-v2').valid)
        policy.reply = replace(reply, reasoning_content='actual separate reasoning')
        self.assertEqual(checked.respond([]).status, 'response_error')
        self.assertTrue(stop.is_set())
        stop.clear()
        policy.reply = replace(reply, status='transport_error')
        self.assertEqual(checked.respond([]).status, 'transport_error')
        self.assertTrue(stop.is_set())


class ChunkWorkerTests(unittest.TestCase):
    def test_failed_supplement_never_starts_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=root/'pilot_r2/own_c0_s0/chunk_0010/worker.json'
            config.parent.mkdir(parents=True)
            config.write_text(json.dumps({'train':['train'], 'eval':['eval']}))
            (root/'pretrain_supplemental.json').write_text(json.dumps([{'id':'baseline', 'command':['baseline']}]))
            with patch('ops.phase4_recovery.subprocess.run', side_effect=subprocess.CalledProcessError(1,['baseline'])) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    chunk_worker(config)
                self.assertEqual(run.call_count,1)
            self.assertFalse((root/'baseline.done.json').exists())

    def test_supplement_once_then_train_then_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=root/'pilot_r2/own_c0_s0/chunk_0010/worker.json'
            config.parent.mkdir(parents=True)
            config.write_text(json.dumps({'train':['train'], 'eval':['eval']}))
            (root/'pretrain_supplemental.json').write_text(json.dumps([{'id':'baseline', 'command':['baseline']}]))
            with patch('ops.phase4_recovery.subprocess.run') as run:
                chunk_worker(config)
                self.assertEqual([c.args[0] for c in run.call_args_list],[['baseline'],['train'],['eval']])
                run.reset_mock()
                chunk_worker(config)
                self.assertEqual([c.args[0] for c in run.call_args_list],[['train'],['eval']])


if __name__ == '__main__':
    unittest.main()
