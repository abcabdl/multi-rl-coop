"""Regression tests for restoring physical-device occupiers from a CUDA-hidden controller."""
import unittest
from unittest.mock import patch
from ops.gpu5_with_occupiers import holder_cuda_environment, restoration_environment


class OccupierEnvironment(unittest.TestCase):
    def test_empty_controller_mask_does_not_hide_original_devices(self):
        parent = {'CUDA_VISIBLE_DEVICES': '', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'PATH': '/bin'}
        self.assertEqual(restoration_environment(parent, {}), {'PATH': '/bin'})
        self.assertEqual(parent['CUDA_VISIBLE_DEVICES'], '')

    def test_original_routing_is_retained_exactly(self):
        original = {'CUDA_VISIBLE_DEVICES': '1,0', 'CUDA_DEVICE_ORDER': 'FASTEST_FIRST'}
        actual = restoration_environment({'CUDA_VISIBLE_DEVICES': '', 'PATH': '/bin'}, original)
        self.assertEqual(actual, dict(original, PATH='/bin'))

    def test_unrelated_environment_is_not_archived(self):
        with patch('pathlib.Path.read_bytes', return_value=b'PATH=/bin\0UNRELATED_SECRET=test-only\0CUDA_VISIBLE_DEVICES=0,1\0'):
            self.assertEqual(holder_cuda_environment(123), {'CUDA_VISIBLE_DEVICES': '0,1'})

    def test_missing_device_variables_stay_unset(self):
        with patch('pathlib.Path.read_bytes', return_value=b'PATH=/bin\0'):
            self.assertEqual(holder_cuda_environment(123), {})

    def test_unreadable_holder_environment_fails_before_release(self):
        with patch('pathlib.Path.read_bytes', side_effect=PermissionError), self.assertRaises(PermissionError):
            holder_cuda_environment(123)


if __name__ == '__main__':
    unittest.main()
