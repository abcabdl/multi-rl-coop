"""Linux-only mocked handoff contracts; never touch an actual GPU."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

if os.name == 'posix':
    from ops import gpu5_with_occupiers as handoff


@unittest.skipUnless(os.name == 'posix', 'fcntl handoff runs on Linux')
class HandoffTests(unittest.TestCase):
    def exercise(self, fail=False, dry=False, timeout=False):
        with tempfile.TemporaryDirectory() as tmp:
            job = MagicMock(pid=12345)
            job.poll.return_value = None if timeout else 0
            job.returncode = 0
            restored = MagicMock(pid=12346)
            calls = [RuntimeError('launch failed'), restored] if fail else [job, restored]
            with patch.object(handoff, 'WORKSPACE', Path(tmp)), \
                 patch.object(handoff, 'holders', return_value=[(123, ['python', handoff.OCCUPY, '--device', '0'])]), \
                 patch.object(handoff, 'memory', return_value=21829), \
                 patch.object(handoff, 'wait_memory', side_effect=[0, 0, 21829]), \
                 patch.object(handoff, 'process_groups', return_value={12345}), \
                 patch.object(handoff, 'stop_groups') as stop, \
                 patch.object(handoff.os, 'kill') as kill, \
                 patch.object(handoff.time, 'sleep'), \
                 patch.object(handoff.subprocess, 'Popen', side_effect=calls) as popen:
                out = Path(tmp) / 'out'
                if timeout:
                    with patch.object(handoff.time, 'monotonic', side_effect=[0, 2, 3]), self.assertRaises(TimeoutError):
                        handoff.run(0, ['test'], out, seconds=1)
                elif fail:
                    with self.assertRaises(RuntimeError):
                        handoff.run(0, ['test'], out)
                else:
                    self.assertEqual(handoff.run(0, ['test'], out, dry_run=dry), 0)
                if dry:
                    kill.assert_not_called()
                    popen.assert_not_called()
                else:
                    self.assertEqual(popen.call_count, 2)
                    self.assertTrue((out / 'gpu_after.json').is_file())
                    self.assertEqual(popen.call_args.args[0], ['python', handoff.OCCUPY, '--device', '0'])

    def test_success_restores_exact_holder_command(self):
        self.exercise()

    def test_launch_failure_restores_holder(self):
        self.exercise(fail=True)

    def test_dry_run_never_releases(self):
        self.exercise(dry=True)

    def test_timeout_restores_holder(self):
        self.exercise(timeout=True)

    def test_duplicate_matching_holders_and_ambiguous_commands(self):
        command = ['python', handoff.OCCUPY, '--device', '0']
        for ambiguous in (False, True):
            with tempfile.TemporaryDirectory() as tmp, \
                 patch.object(handoff, 'WORKSPACE', Path(tmp)), \
                 patch.object(handoff, 'holders', return_value=[(123, command), (456, command + (['--different'] if ambiguous else []))]), \
                 patch.object(handoff, 'memory', return_value=21829), \
                 patch.object(handoff.os, 'kill') as kill:
                if ambiguous:
                    with self.assertRaises(RuntimeError):
                        handoff.run(0, [], Path(tmp) / 'out', dry_run=True)
                else:
                    self.assertEqual(handoff.run(0, [], Path(tmp) / 'out', dry_run=True), 0)
                kill.assert_not_called()

    def test_gpu_and_duration_guards(self):
        for gpu, seconds in ((2, 100), (0, 18000), (0, 0)):
            with self.assertRaises(ValueError):
                handoff.run(gpu, ['test'], '/unused', seconds)


if __name__ == '__main__':
    unittest.main()
