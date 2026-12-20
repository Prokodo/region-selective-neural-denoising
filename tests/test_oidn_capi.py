import ctypes
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.research_pipeline.denoising.oidn_capi import DefaultDeviceOIDN, oidn_implementation_record, validate_oidn_implementation


class _FakeFunction:
    def __init__(self, name: str, calls: list[tuple], result = None):
        self.name = name
        self.calls = calls
        self.restype = None
        self.argtypes = None
        self.result = result

    def __call__(self, *args):
        self.calls.append((self.name, *args))
        return self.result(*args) if callable(self.result) else self.result


class _FakeOIDN:
    def __init__(self):
        self.calls: list[tuple] = []
        self.next_buffer = 100
        self.next_filter = 200
        for name in (
                "oidnCommitDevice", "oidnSyncDevice", "oidnWriteBuffer", "oidnReadBuffer",
                "oidnSetFilterImage", "oidnSetFilterBool", "oidnSetFilterFloat", "oidnSetFilterInt",
                "oidnCommitFilter", "oidnExecuteFilter", "oidnReleaseFilter", "oidnReleaseBuffer",
                "oidnReleaseDevice",
        ):
            setattr(self, name, _FakeFunction(name, self.calls))

        self.oidnNewDevice = _FakeFunction("oidnNewDevice", self.calls, 1)
        self.oidnNewBuffer = _FakeFunction("oidnNewBuffer", self.calls)
        self.oidnNewFilter = _FakeFunction("oidnNewFilter", self.calls)

        self.oidnGetDeviceError = _FakeFunction("oidnGetDeviceError", self.calls)
        self.oidnNewBuffer.result = self._buffer
        self.oidnNewFilter.result = self._filter
        self.oidnGetDeviceError.result = self._no_error

    def _buffer(self, *_):
        result = self.next_buffer
        self.next_buffer += 1
        return result

    def _filter(self, *_):
        result = self.next_filter
        self.next_filter += 1
        return result

    def _no_error(self, _device, message):
        message._obj.value = None
        return 0


class _DllCookie:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class OidnCapiTests(unittest.TestCase):
    def test_default_device_filter_execution_and_release_order(self):
        api = _FakeOIDN()
        cookie = _DllCookie()
        color = np.ones((2, 3, 3), dtype = np.float32)

        with (
            patch("src.research_pipeline.denoising.oidn_capi.os.add_dll_directory", return_value = cookie) as add_dir,
            patch("src.research_pipeline.denoising.oidn_capi.ctypes.CDLL", return_value = api) as load_dll,
            patch("src.research_pipeline.denoising.oidn_capi.time.perf_counter_ns", side_effect = [10, 1_000_010]),
        ):
            device = DefaultDeviceOIDN(Path("native/oidn/bin"))
            filt, output, width, height = device.make_filter(color, color, color)
            elapsed_ms = device.execute_group([filt])
            result = device.read_output(output, width, height)
            device.close()

        self.assertEqual(add_dir.call_args.args[0], str(Path("native/oidn/bin").resolve()))
        self.assertTrue(str(load_dll.call_args.args[0]).endswith("OpenImageDenoise.dll"))
        self.assertTrue(cookie.closed)
        self.assertEqual((width, height), (3, 2))
        self.assertEqual(result.shape, (2, 3, 3))
        self.assertEqual(elapsed_ms, 1.0)

        names = [row[0] for row in api.calls]
        self.assertEqual(names[:3], ["oidnNewDevice", "oidnCommitDevice", "oidnGetDeviceError"])
        self.assertEqual(names.count("oidnNewBuffer"), 4)
        self.assertEqual(names.count("oidnWriteBuffer"), 4)
        self.assertEqual(names.count("oidnSetFilterImage"), 4)
        self.assertEqual(names[names.index("oidnCommitFilter"):names.index("oidnCommitFilter") + 2], ["oidnCommitFilter", "oidnGetDeviceError"])

        execute = names.index("oidnExecuteFilter")
        self.assertEqual(names[execute:execute + 3], ["oidnExecuteFilter", "oidnSyncDevice", "oidnGetDeviceError"])
        self.assertEqual(names[-7:], [
            "oidnReadBuffer", "oidnReleaseFilter", "oidnReleaseBuffer",
            "oidnReleaseBuffer", "oidnReleaseBuffer", "oidnReleaseBuffer",
            "oidnReleaseDevice"
        ])

    def test_implementation_record_is_hash_locked(self):
        record = oidn_implementation_record()
        validate_oidn_implementation(record)
        with self.assertRaises(ValueError):
            validate_oidn_implementation({**record, "sha256": "0" * 64})


if __name__ == "__main__":
    unittest.main()
