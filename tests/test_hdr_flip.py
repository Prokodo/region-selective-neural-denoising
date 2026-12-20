from importlib import metadata
import unittest
from unittest.mock import patch

import numpy as np

from src.research_pipeline.denoising.hdr_flip import _load_official_flip, evaluate_hdr_flip


class _FakeFlipAPI:
    def __init__(self):
        self.call = None

    def evaluate(self, reference, test, mode, *, applyMagma, parameters):
        self.call = (reference.copy(), test.copy(), mode, applyMagma, parameters.copy())
        error = np.full(reference.shape[:2], 0.125, dtype = np.float32)
        return error, 0.125, {"ppd": np.float64(parameters["ppd"]), "numExposures": np.int64(3)}


class HdrFlipTests(unittest.TestCase):
    def test_wrapper_calls_hdr_flip_17_with_linear_rgb_aces_and_requested_ppd(self):
        api = _FakeFlipAPI()
        test = np.full((2, 3, 3), 0.75, dtype = np.float64)
        reference = np.full((2, 3, 3), 1.0, dtype = np.float64)
        with patch("src.research_pipeline.denoising.hdr_flip._load_official_flip", return_value = api):
            result = evaluate_hdr_flip(reference, test, ppd = 67.0)

        actual_reference, actual_test, mode, apply_magma, parameters = api.call
        self.assertEqual(actual_reference.dtype, np.float32)
        self.assertEqual(actual_test.dtype, np.float32)
        np.testing.assert_array_equal(actual_reference, reference.astype(np.float32))
        np.testing.assert_array_equal(actual_test, test.astype(np.float32))

        self.assertEqual((mode, apply_magma), ("HDR", False))
        self.assertEqual(parameters, {"ppd": 67.0, "tonemapper": "ACES"})
        self.assertEqual(result["mean"], 0.125)
        self.assertEqual(result["error_map"].shape, (2, 3))
        self.assertEqual(result["parameters"], {"ppd": 67.0, "numExposures": 3.0})
        self.assertEqual(result["implementation"], "NVlabs/flip Python API; flip-evaluator==1.7")

    def test_wrapper_rejects_invalid_inputs_before_loading_the_evaluator(self):
        reference = np.ones((2, 2, 3), dtype = np.float32)
        invalid_cases = [
            (reference[:, :1], reference, 67.0, None),
            (reference, np.full_like(reference, np.nan), 67.0, None),
            (reference, -np.ones_like(reference), 67.0, None),
            (reference, reference, 0.0, None),
            (reference, reference, 67.0, {"ppd": 60.0, "tonemapper": "ACES"}),
            (reference, reference, 67.0, {"ppd": 67.0, "tonemapper": "linear"}),
        ]

        with patch("src.research_pipeline.denoising.hdr_flip._load_official_flip") as load_api:
            for ref, image, ppd, parameters in invalid_cases:
                with self.subTest(shape = image.shape, ppd = ppd, parameters = parameters), self.assertRaises(ValueError):
                    evaluate_hdr_flip(ref, image, ppd = ppd, parameters = parameters)

        load_api.assert_not_called()

    def test_loader_rejects_a_different_evaluator_version(self):
        with (
            patch.object(metadata, "version", return_value = "1.8"),
            self.assertRaisesRegex(RuntimeError, "Expected official flip-evaluator 1.7"),
        ):
            _load_official_flip()


if __name__ == "__main__":
    unittest.main()
