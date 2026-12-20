import contextlib
import io
import json
import os
import platform
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.research_pipeline.data.catalog import resolve_path
from src.research_pipeline.publication import orchestration as publication_orchestration
from src.research_pipeline import cli as repository_cli
from tests.support import parse_json
from src.research_pipeline.experiments.scene_expansion_12 import runner as scene_expansion_12_runner
from src.research_pipeline.experiments.diagnostics import targeted as targeted_validation


class CliPreflightTests(unittest.TestCase):
    def test_round_robin_cli_plan_does_not_dispatch_gpu(self):
        output = io.StringIO()
        with (
            patch("src.research_pipeline.cli.subprocess.run") as dispatch,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(repository_cli.main(["round-robin", "--stage", "plan"]), 0)

        dispatch.assert_not_called()
        report = parse_json(output.getvalue())

        self.assertEqual(report["status"], "PLAN_ONLY")
        self.assertFalse(report["gpu_work_started"])
        self.assertEqual(report["quality_units"], 24)

    def test_prepare_prints_plan_when_external_inputs_are_not_packaged(self):
        output = io.StringIO()
        with (patch.dict(os.environ, {}, clear = True), contextlib.redirect_stdout(output)):
            self.assertEqual(repository_cli._prepare(repository_cli.DEFAULT_CONFIG), 0)

        report = parse_json(output.getvalue())

        self.assertFalse(report["gpu_work_started"])
        self.assertFalse(report["writes_performed"])
        self.assertTrue(report["ordered_stages"])

    def test_publication_dry_run_without_external_inputs(self):
        output = io.StringIO()
        with (
            patch.dict(os.environ, {}, clear = True),
            patch("src.research_pipeline.cli.subprocess.run") as dispatch,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(repository_cli.main(["reproduce", "--profile", "publication", "--dry-run"]), 0)

        dispatch.assert_not_called()
        report = parse_json(output.getvalue())

        self.assertEqual(report["status"], "DRY_RUN_READY_EXTERNAL_DEPENDENCIES_MISSING")
        self.assertFalse(report["gpu_work_started"])
        self.assertFalse(report["writes_performed"])
        self.assertIn("ordered_stages", report)
        self.assertNotIn("--mode analysis", json.dumps(report))

    def test_full_execute_blocks_before_work_when_external_data_are_absent(self):
        output = io.StringIO()
        # Intercept worker dispatch so a preflight regression cannot start an experiment.
        with (
            patch.dict(os.environ, {}, clear = True),
            patch("src.research_pipeline.cli.shutil.which", return_value = None),
            patch.object(publication_orchestration, "_invoke_step") as dispatch,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(repository_cli.main(["reproduce", "--profile", "publication", "--execute"]), 2)

        dispatch.assert_not_called()
        report = parse_json(output.getvalue())

        self.assertEqual(report["status"], "BLOCKED_BEFORE_EXECUTION")
        self.assertFalse(report["gpu_work_started"])
        self.assertFalse(report["writes_performed"])

    def test_external_dataset_root_can_be_relocated_explicitly(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "datasets").mkdir()

            with patch.dict(os.environ, {"RESEARCH_DATA_ROOT": str(root)}):
                self.assertEqual(scene_expansion_12_runner._source_experiment_root({}), root.resolve())

    def test_native_oidn_paths_can_be_supplied_without_editing_runtime_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary_dir = root / "oidn-bin"
            binary_dir.mkdir()
            (binary_dir / "OpenImageDenoise.dll").write_bytes(b"oidn-core")
            (binary_dir / "OpenImageDenoise_device_cuda.dll").write_bytes(b"oidn-cuda")

            cudart = root / "cudart.dll"
            cudart.write_bytes(b"cuda-runtime")
            env = {
                "RESEARCH_OIDN_BIN": str(binary_dir),
                "RESEARCH_CUDART_DLL": str(cudart),
            }

            with (
                patch.dict(os.environ, env, clear = False),
                patch("src.research_pipeline.experiments.diagnostics.gpu_cost_study._cuda_runtime_path",
                    return_value = root / "unused-cudart.dll"),
            ):
                resolved = scene_expansion_12_runner._runtime(
                    {"existing_runtime_config": "configs/base_runtime.yaml"}, "oidn_cuda")

            self.assertEqual(Path(resolved["binary_dir"]), binary_dir.resolve())
            self.assertEqual(resolved["oidn_implementation"]["id"], "research_pipeline.denoising.oidn_capi.DefaultDeviceOIDN")
            self.assertEqual(len(resolved["oidn_implementation"]["sha256"]), 64)
            self.assertEqual(Path(resolved["cudart_path"]), cudart.resolve())
            self.assertEqual(len(resolved["runtime_hashes"]), 3)

    def test_current_falcor_media_root_is_explicit_and_legacy_prefix_is_not_an_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            expected = Path(temp) / "scene" / "texture.exr"
            with patch.object(targeted_validation, "FALCOR_MEDIA_ROOT", Path(temp)):
                result = Path(targeted_validation._media_scene("scene/texture.exr"))

            self.assertEqual(result, expected.resolve())
            legacy = resolve_path(Path(temp), r"legacy-falcor-root\chk\falcor_media\7acdf8b0\scene\texture.exr")
            self.assertEqual(legacy, (Path(temp) / "legacy-falcor-root/chk/falcor_media/7acdf8b0/scene/texture.exr").resolve())
            self.assertNotEqual(legacy, expected.resolve())

    def test_doctor_reports_missing_external_manifest_without_crashing(self):
        output = io.StringIO()
        home = str(Path.home())
        # Supply Windows version information without invoking system commands.
        with (
            patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}, clear = True),
            patch("src.research_pipeline.cli.shutil.which", return_value = None),
            patch.object(platform, "win32_ver", return_value = ("10", "10.0.22621", "", "")),
            patch("src.research_pipeline.cli.subprocess.run") as dispatch,
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(repository_cli._doctor(repository_cli.DEFAULT_CONFIG), 0)

        dispatch.assert_not_called()
        report = parse_json(output.getvalue())

        self.assertEqual(report["status"], "READY_ANALYSIS_ONLY")
        self.assertFalse(report["runtime_rendering_executed"])

        checks = {row["name"]: row for row in report["checks"]}
        self.assertEqual(checks["external experiment inputs"]["status"], "EXTERNAL_DATA_OR_MANIFEST_MISSING")

    def test_report_flag_cannot_overwrite_manuscript(self):
        with (
            patch.object(repository_cli, "_report") as report,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as caught,
        ):
            repository_cli.main(["report", "--generate-manuscript"])

        report.assert_not_called()
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
