import subprocess
import unittest
from unittest.mock import Mock, patch

from src.research_pipeline.experiments.denoiser_comparison import optix, optix_study
from src.research_pipeline.experiments.scene_expansion_12.runner import _experiment_root
from src.research_pipeline.experiments.six_scene.confirmatory import _validate_replay_hardware
from src.research_pipeline.core.hardware import (
    gpu_execution_fingerprint,
    gpu_inventory_fingerprint,
    parse_nvidia_smi_inventory,
    probe_nvidia_devices,
    validate_gpu_policy,
)


class HardwarePortabilityTests(unittest.TestCase):
    def test_inventory_parser_keeps_uuid_model_and_driver(self):
        devices = parse_nvidia_smi_inventory(
            "1, GPU-b, NVIDIA A100-SXM4-80GB, 580.30\n"
            "0, GPU-a, NVIDIA RTX 6000 Ada Generation, 581.12\n"
        )

        self.assertEqual([device["index"] for device in devices], ["0", "1"])
        self.assertEqual(devices[0]["uuid"], "GPU-a")
        self.assertEqual(devices[0]["driver_version"], "581.12")

    def test_compatible_policy_accepts_a_different_gpu_identity(self):
        devices = parse_nvidia_smi_inventory("0, GPU-other, NVIDIA A100-SXM4-80GB, 580.30\n")
        result = validate_gpu_policy(
            {"device_policy": "compatible_any", "reference_device": "NVIDIA GeForce RTX 5060 Ti"},
            devices,
        )

        self.assertEqual(result["status"], "ACCEPTED_COMPATIBLE_DEVICE")
        self.assertNotEqual(devices[0]["name"], result["reference_device"])

    def test_strict_policy_retains_original_device_and_driver_check(self):
        policy = {
            "device_policy": "strict_identity", "expected_device": "NVIDIA GeForce RTX 5060 Ti",
            "expected_driver": "617.42", "forbid_other_gpus": True
        }

        original = parse_nvidia_smi_inventory("0, GPU-original, NVIDIA GeForce RTX 5060 Ti, 617.42\n")
        self.assertEqual(validate_gpu_policy(policy, original)["status"], "STRICT_DEVICE_MATCH")

        other = parse_nvidia_smi_inventory("0, GPU-other, NVIDIA A100-SXM4-80GB, 580.30\n")
        with self.assertRaisesRegex(RuntimeError, "Strict GPU replay requires"):
            validate_gpu_policy(policy, other)

    def test_strict_policy_can_reject_additional_visible_devices(self):
        policy = {
            "device_policy": "strict_identity", "expected_device": "NVIDIA GeForce RTX 5060 Ti",
            "expected_driver": "617.42", "forbid_other_gpus": True
        }
        devices = parse_nvidia_smi_inventory(
            "0, GPU-original, NVIDIA GeForce RTX 5060 Ti, 617.42\n"
            "1, GPU-other, NVIDIA A100-SXM4-80GB, 580.30\n"
        )

        with self.assertRaisesRegex(RuntimeError, "additional visible NVIDIA devices"):
            validate_gpu_policy(policy, devices)

    def test_locked_confirmatory_configuration_rejects_another_compatible_gpu(self):
        other = parse_nvidia_smi_inventory("0, GPU-other, NVIDIA A100-SXM4-80GB, 580.30\n")

        from src.research_pipeline.experiments.six_scene.confirmatory import _load_config

        with self.assertRaisesRegex(RuntimeError, "Strict GPU replay requires"):
            _validate_replay_hardware(_load_config(), other)

    def test_locked_cross_denoiser_configuration_checks_device_and_driver(self):
        other = parse_nvidia_smi_inventory("0, GPU-other, NVIDIA GeForce RTX 5060 Ti, 580.30\n")
        with (
            patch(
                "src.research_pipeline.experiments.denoiser_comparison.optix.probe_nvidia_devices",
                return_value = other,
            ),
            self.assertRaisesRegex(RuntimeError, "driver 617.42"),
        ):
            optix._validate_cross_replay_hardware()

    def test_standalone_optix_pilot_is_portable_with_an_explicit_strict_option(self):
        other = parse_nvidia_smi_inventory("0, GPU-other, NVIDIA RTX 6000 Ada Generation, 581.12\n")
        portable = optix_study._standalone_pilot_hardware_policy()

        self.assertEqual(validate_gpu_policy(portable, other)["status"], "ACCEPTED_COMPATIBLE_DEVICE")
        strict = optix_study._standalone_pilot_hardware_policy(strict_original_hardware = True)
        self.assertEqual(strict["expected_device"], "NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual(strict["expected_driver"], "617.42")

        with self.assertRaisesRegex(RuntimeError, "Strict GPU replay requires"):
            validate_gpu_policy(strict, other)

        self.assertEqual(optix_study.PILOT_ROOT.parent.name, "benchmark")

    def test_optix_report_renders_a_blocked_runtime_without_gpu_metadata(self):
        report = optix_study._render_report({
            "status": "BLOCKED", "backend": None,
            "backend_build": None, "units": []
        })

        self.assertIn("**GPU inventory:** not recorded", report)
        self.assertIn("backend selected `unknown`", report)

    def test_active_output_root_accepts_benchmark_and_rejects_historical_tree(self):
        self.assertEqual(_experiment_root({"output_root": "runs/benchmark"}).name, "benchmark")

        with self.assertRaisesRegex(ValueError, "outside an approved isolated namespace"):
            _experiment_root({"output_root": "runs/unapproved_source"})

    def test_device_fingerprint_changes_with_gpu_or_driver(self):
        first = parse_nvidia_smi_inventory("0, GPU-a, NVIDIA RTX 6000 Ada Generation, 581.12\n")
        other_gpu = parse_nvidia_smi_inventory("0, GPU-b, NVIDIA A100-SXM4-80GB, 580.30\n")
        other_driver = parse_nvidia_smi_inventory("0, GPU-a, NVIDIA RTX 6000 Ada Generation, 582.00\n")

        self.assertNotEqual(gpu_inventory_fingerprint(first), gpu_inventory_fingerprint(other_gpu))
        self.assertNotEqual(gpu_inventory_fingerprint(first), gpu_inventory_fingerprint(other_driver))

    def test_execution_fingerprint_changes_with_cuda_gpu_selection(self):
        devices = parse_nvidia_smi_inventory(
            "0, GPU-a, NVIDIA RTX 6000 Ada Generation, 581.12\n"
            "1, GPU-b, NVIDIA RTX 6000 Ada Generation, 581.12\n"
        )
        first = gpu_execution_fingerprint(devices, cuda_visible_devices = "0", selected_device_ordinal = 0)
        second = gpu_execution_fingerprint(devices, cuda_visible_devices = "1", selected_device_ordinal = 0)
        third = gpu_execution_fingerprint(devices, cuda_visible_devices = "1", selected_device_ordinal = 1)

        self.assertNotEqual(first, second)
        self.assertNotEqual(second, third)

    def test_probe_uses_non_benchmark_identity_query(self):
        runner = Mock(return_value = subprocess.CompletedProcess(
            args = [], returncode = 0, stdout = "0, GPU-a, NVIDIA RTX 6000 Ada Generation, 581.12\n", stderr = ""))

        devices = probe_nvidia_devices(run = runner)
        runner.assert_called_once()
        self.assertIn("--query-gpu=index,uuid,name,driver_version", runner.call_args.args[0])
        self.assertEqual(devices[0]["uuid"], "GPU-a")


if __name__ == "__main__":
    unittest.main()
