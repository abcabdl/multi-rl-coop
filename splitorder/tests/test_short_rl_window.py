import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from ops import short_rl_window as window


class ShortWindow(unittest.TestCase):
    def exercise(self, train_exit=0, eval_exit=0, raises=False):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'next_worker.json').write_text(json.dumps({'train': ['train'], 'eval': ['eval']}))
            server, trainer = Mock(), Mock()
            server.wait.return_value = 0
            trainer.wait.return_value = train_exit
            restored_order = []
            def restore(path, gpu):
                restored_order.append(gpu)
                return {'restored': True, 'job_exit_code': train_exit if gpu == 1 else 0}
            def evaluate(command, **kwargs):
                self.assertEqual(restored_order, [1])
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
                self.assertEqual(command, ['eval'])
                if raises:
                    raise OSError('simulated eval launch failure')
                return Mock(returncode=eval_exit)
            with patch.object(window, 'launch', side_effect=[server, trainer]), \
                 patch.object(window, 'restored', side_effect=restore), \
                 patch.object(window.subprocess, 'run', side_effect=evaluate) as run:
                if train_exit or eval_exit or raises:
                    with self.assertRaises((RuntimeError, OSError)):
                        window.run_pilot_chunk(folder, 'own_c0', 4.13, 10, None, 19100)
                else:
                    window.run_pilot_chunk(folder, 'own_c0', 4.13, 10, None, 19100)
                if train_exit:
                    run.assert_not_called()
                self.assertEqual(restored_order, [1, 0])
                self.assertTrue((folder/'chunk_0010/server_done').exists())
                result = json.loads((folder/'chunk_0010/stage_result.json').read_text())
                self.assertEqual(result['client_exit'], train_exit)
                server.wait.assert_called_once()

    def test_restore_trainer_before_eval(self):
        self.exercise()

    def test_eval_failure_still_restores_server(self):
        self.exercise(eval_exit=1)

    def test_eval_launch_failure_still_restores_server(self):
        self.exercise(raises=True)

    def test_train_failure_skips_eval_and_restores_server(self):
        self.exercise(train_exit=1)


if __name__ == '__main__':
    unittest.main()
