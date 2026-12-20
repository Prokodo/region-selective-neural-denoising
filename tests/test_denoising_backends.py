import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.research_pipeline.data.geometry import Rect, Region
from src.research_pipeline.denoising.backends import BackendConfig, OidnBackendAdapter


class _FakeCudaRuntime:
    def __init__(self, path, device_id, stream_flags):
        self.closed = False
        self.args = (Path(path), device_id, stream_flags)

    def close(self):
        self.closed = True


class _FakeStreamOIDN:
    def __init__(self, binary_dir, cuda, quality, input_scale):
        self.calls = []
        self.closed = False
        self.output_value = 7.0
        self.output_shape = None
        self.filter_specs = [object()]
        self.args = (Path(binary_dir), cuda, quality, input_scale)

    def make_filter(self, color, albedo, normal):
        self.output_shape = color.shape
        self.calls.append(("make_filter", color.shape, albedo.shape, normal.shape))
        return 1, 2, color.shape[1], color.shape[0]

    def execute_calls(self):
        self.calls.append(("execute_calls",))

    def sync(self):
        self.calls.append(("sync",))

    def read_outputs(self):
        self.calls.append(("read_outputs",))
        return [np.full(self.output_shape, self.output_value, dtype = np.float32)], {}

    def close(self):
        self.closed = True


class DenoisingBackendTests(unittest.TestCase):
    def test_oidn_adapter_crops_and_replaces_only_the_requested_core(self):
        runtime_instances = []
        stream_instances = []

        def create_runtime(*args):
            runtime = _FakeCudaRuntime(*args)
            runtime_instances.append(runtime)
            return runtime

        def create_stream(*args):
            stream = _FakeStreamOIDN(*args)
            stream_instances.append(stream)
            return stream

        adapter = OidnBackendAdapter(
            Path("native/oidn/bin"),
            Path("native/cuda/bin/cudart64_12.dll"),
            quality = 6,
            input_scale = 1.0,
            device_id = 2,
            stream_flags = 1,
        )

        with (
            patch("src.research_pipeline.workers.gpu_cost.CudaRuntime", side_effect = create_runtime),
            patch("src.research_pipeline.workers.gpu_cost.StreamOIDN", side_effect = create_stream),
        ):
            adapter.initialize(BackendConfig(width = 8, height = 6))

            color = np.ones((6, 8, 3), dtype = np.float32)
            albedo = np.full_like(color, 2.0)
            normal = np.full_like(color, 3.0)
            cache = np.arange(color.size, dtype = np.float32).reshape(color.shape)
            region = Region(4, Rect(1, 1, 6, 4), Rect(2, 2, 3, 2))

            result = adapter.denoise_regions(color, albedo, normal, [region], cache)
            stream = stream_instances[0]

            np.testing.assert_array_equal(result[2:4, 2:5], np.full((2, 3, 3), 7.0, dtype = np.float32))
            mask = np.zeros((6, 8), dtype = bool)
            mask[2:4, 2:5] = True

            np.testing.assert_array_equal(result[~mask], cache[~mask])
            self.assertEqual(stream.calls, [
                ("make_filter", (4, 6, 3), (4, 6, 3), (4, 6, 3)),
                ("execute_calls",), ("sync",), ("read_outputs",),
            ])
            self.assertEqual(stream.filter_specs, [])
            adapter.close()

        self.assertEqual(runtime_instances[0].args[1:], (2, 1))
        self.assertEqual(stream_instances[0].args[2:], (6, 1.0))

        self.assertTrue(stream_instances[0].closed)
        self.assertTrue(runtime_instances[0].closed)

    def test_oidn_adapter_rejects_invalid_images_before_filter_creation(self):
        stream_instances = []
        adapter = OidnBackendAdapter(Path("oidn"), Path("cudart"), quality = 6)
        with (
            patch("src.research_pipeline.workers.gpu_cost.CudaRuntime", side_effect = _FakeCudaRuntime),
            patch("src.research_pipeline.workers.gpu_cost.StreamOIDN", side_effect = lambda *args: stream_instances.append(_FakeStreamOIDN(*args)) or stream_instances[-1]),
        ):
            adapter.initialize(BackendConfig(width = 2, height = 2))
            color = np.ones((2, 2, 3), dtype = np.float32)

            invalid = color.copy()
            invalid[0, 0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "finite float32"):
                adapter.denoise_full(invalid, color, color)

            self.assertEqual(stream_instances[0].calls, [])
            adapter.close()


if __name__ == "__main__":
    unittest.main()
