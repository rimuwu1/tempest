"""Per-process GPU memory from NVML: an unlisted or unreadable process is unknown, never zero."""
import os
import tempfile
import unittest
from unittest import mock

from serve.service import Service
from serve.util import vram


class ProcessMemory(unittest.TestCase):
    def test_a_listed_process_sums_its_cards(self):
        rows = {0: [(10, 3 << 30), (7, 1 << 30)], 1: [(7, 2 << 30)]}
        with mock.patch.object(vram, "processes", side_effect=lambda g: rows[g]):
            self.assertEqual(vram.process_by_gpu(7, [0, 1]), {0: 1024, 1: 2048})
            self.assertEqual(vram.process_mib(7, [0, 1]), 3072)

    def test_an_unlisted_process_is_unknown_not_zero(self):
        with mock.patch.object(vram, "processes", return_value=[(10, 3 << 30)]):
            self.assertIsNone(vram.process_by_gpu(7, [0]))
            self.assertIsNone(vram.process_mib(7, [0]))
        with mock.patch.object(vram, "processes", return_value=[]):
            self.assertIsNone(vram.process_mib(7, [0]))

    def test_an_unreadable_amount_is_unknown(self):
        with mock.patch.object(vram, "processes", return_value=[(7, None)]):
            self.assertIsNone(vram.process_mib(7, [0]))

    def test_holders_say_when_a_size_is_unreadable(self):
        with mock.patch.object(vram, "processes", return_value=[(7, None), (8, 2 << 30)]), \
                mock.patch.object(vram, "_command", side_effect=lambda pid: f"cmd{pid}"):
            text = vram.holders([0], ignore=None)
        self.assertIn("pid 7 (cmd7) an unreadable amount on GPU 0", text)
        self.assertIn("pid 8 (cmd8) 2.0 GiB on GPU 0", text)

    def test_the_not_available_marker_reads_as_unknown(self):
        self.assertEqual(vram._NOT_AVAILABLE, 2**64 - 1)


class AmdSysfsVram(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        dev = os.path.join(self.root, "card0", "device")
        os.makedirs(dev)
        with open(os.path.join(dev, "vendor"), "w", encoding="ascii") as fp:
            fp.write("0x1002\n")
        with open(os.path.join(dev, "mem_info_vram_total"), "w", encoding="ascii") as fp:
            fp.write(str(20480 << 20) + "\n")
        with open(os.path.join(dev, "mem_info_vram_used"), "w", encoding="ascii") as fp:
            fp.write(str(4096 << 20) + "\n")

    def tearDown(self):
        self._tmp.cleanup()

    def test_free_and_used_mib_read_amd_sysfs_when_nvml_absent(self):
        nv_off = mock.MagicMock()
        nv_off.ok.return_value = False
        with mock.patch.object(vram, "_Nvml", return_value=nv_off):
            self.assertEqual(vram.free_mib(0, drm_root=self.root), 16384)
            self.assertEqual(vram.used_mib(0, drm_root=self.root), 4096)
            self.assertIsNone(vram.free_mib(1, drm_root=self.root))
            self.assertIsNone(vram.used_mib(1, drm_root=self.root))

    def test_service_free_and_used_vram_mib_delegate_to_vram(self):
        svc = Service.__new__(Service)
        svc.gpu_index = 1
        svc.gpu_indices = [0, 1]
        with mock.patch.object(vram, "free_mib", return_value=12345) as fm, \
                mock.patch.object(vram, "used_mib", side_effect=[1000, 2000]) as um:
            self.assertEqual(svc.free_vram_mib(), 12345)
            self.assertEqual(svc.used_vram_mib(), 3000)
        fm.assert_called_once_with(1)
        self.assertEqual(um.call_args_list, [mock.call(0), mock.call(1)])


if __name__ == "__main__":
    unittest.main()
