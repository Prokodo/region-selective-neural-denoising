import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from src.research_pipeline.core import dataset_generation
from src.research_pipeline.data import generation
from src.research_pipeline.experiments.six_scene import confirmatory
from tests.support import REPO_ROOT, read_json, sha256_file, write_json


class DatasetGenerationWorkflowTests(unittest.TestCase):
    def test_historical_catalog_paths_are_not_used_as_active_modules(self):
        manifest = yaml.safe_load((REPO_ROOT / "datasets" / "manifest.yaml").read_text(encoding = "utf-8"))
        generated = [row["generation"] for row in manifest["datasets"].values() if row.get("generation")]
        self.assertTrue(generated)
        self.assertEqual(
            {row["worker"] for row in generated},
            {"src/research_pipeline/data/generation.py"},
        )
        self.assertEqual(
            {row["native_capture_script"] for row in generated},
            {"src/research_pipeline/data/falcor_capture.py"},
        )

        capture = REPO_ROOT / "src" / "research_pipeline" / "data" / "falcor_capture.py"
        implementation = generation.generation_implementation(capture)
        self.assertEqual(implementation["worker_module"], "src.research_pipeline.data.generation")
        self.assertEqual(implementation["worker_path"], "src/research_pipeline/data/generation.py")
        self.assertEqual(implementation["native_capture_script_path"], "src/research_pipeline/data/falcor_capture.py")
        self.assertEqual(implementation["worker_sha256"], sha256_file(REPO_ROOT / implementation["worker_path"]))
        self.assertEqual(implementation["native_capture_script_sha256"], sha256_file(capture))

    def test_worker_command_uses_importable_module_job_interface(self):
        job_path = Path("runs/generated_datasets/.jobs/example.json")
        self.assertEqual(
            dataset_generation._generation_worker_invocation(job_path, generation.GENERATION_MODULE),
            [sys.executable, "-B", "-m", "src.research_pipeline.data.generation", "--job", str(job_path)],
        )

    def test_historical_high_spp_job_is_blocked_before_renderer_launch(self):
        dataset = {
            "generation": {
                "output_dir": "runs/generated_datasets/test_high_spp",
                "input_capture": {"scene_path": "unused.pyscene"},
                "samples_per_pixel_per_seed": 64,
            }
        }

        with (
            patch.object(dataset_generation, "_reuse_registered_generation", return_value = None),
            patch.object(dataset_generation.subprocess, "Popen") as popen,
            self.assertRaisesRegex(ValueError, "no verified accumulated-reference protocol"),
        ):
            dataset_generation._prepare_generated_dataset({"dataset_id": "test_high_spp"}, dataset)

        popen.assert_not_called()
        with self.assertRaisesRegex(ValueError, "at most 16 spp"):
            generation.validate_reference_spp(32)

        generation.validate_reference_spp(16)

    def test_core_job_uses_current_module_and_records_current_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_paths = {
                "worker": Path("src/research_pipeline/data/generation.py"),
                "capture": Path("src/research_pipeline/data/falcor_capture.py"),
                "catalog": Path("datasets/manifest.yaml"),
            }

            for relative_path in source_paths.values():
                source = REPO_ROOT / relative_path
                destination = root / relative_path
                destination.parent.mkdir(parents = True, exist_ok = True)
                shutil.copyfile(source, destination)

            capture = root / source_paths["capture"]
            catalog = root / source_paths["catalog"]

            runtime_bin = root / "vendor" / "Falcor" / "bin"
            runtime_bin.mkdir(parents = True)
            mogwai = runtime_bin / "Mogwai.exe"
            mogwai.write_bytes(b"not executed")

            scene = root / "assets" / "scene.pyscene"
            scene.parent.mkdir(parents = True)
            scene.write_text("scene fixture", encoding = "utf-8")
            dataset = {
                "scene_id": "FixtureScene",
                "sequence_id": "fixture_sequence",
                "split": "test",
                "generation": {
                    "worker": "src/research_pipeline/data/generation.py",
                    "native_capture_script": "src/research_pipeline/data/falcor_capture.py",
                    "output_dir": "runs/generated_datasets/fixture",
                    "runtime_bin": "vendor/Falcor/bin",
                    "mogwai_executable": "vendor/Falcor/bin/Mogwai.exe",
                    "frames": [24, 25],
                    "resolution": [16, 9],
                    "samples_per_pixel_per_seed": 8,
                    "reference_seeds": [20261103, 20261104],
                    "input_capture": {
                        "scene_path": str(scene),
                        "samples_per_pixel": 1,
                        "fixed_seed": 20261102,
                    },
                },
            }

            commands = []
            def fake_popen(command, **_kwargs):
                commands.append(command)
                job = read_json(Path(command[-1]))
                result_path = Path(job["result_path"])
                write_json(
                    result_path,
                    {
                        "status": "COMPLETE",
                        "output_dir": job["output_dir"],
                        "input_manifest": str(Path(job["output_dir"]) / "input_manifest.json"),
                        "generation_implementation": job["generation_implementation"],
                    },
                )

                return SimpleNamespace(wait = lambda: 0)

            with (
                patch.dict(dataset_generation.__dict__, {"ROOT": root, "DATASET_MANIFEST_PATH": catalog}),
                patch.object(dataset_generation, "_find_valid_generated_input_attempt", return_value = None),
                patch.object(dataset_generation.subprocess, "Popen", side_effect = fake_popen),
            ):
                resolved_dataset, generation_result = dataset_generation._prepare_generated_dataset(
                    {"dataset_id": "fixture"},
                    dataset,
                )

        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][1:4], ["-B", "-m", "src.research_pipeline.data.generation"])
        if generation_result is None:
            raise AssertionError("Expected generation result metadata for this job")

        implementation = generation_result["generation_implementation"]
        if implementation is None:
            raise AssertionError("Expected generation implementation metadata for this job")

        self.assertEqual(implementation["worker_path"], "src/research_pipeline/data/generation.py")
        self.assertEqual(implementation["native_capture_script_path"], str(capture))
        self.assertTrue(Path(resolved_dataset["input_dir"]).as_posix().endswith("/inputs"))

    def test_confirmatory_jobs_record_current_capture_and_worker_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp) / "falcor-bin"
            runtime.mkdir()

            mogwai = runtime / "Mogwai.exe"
            mogwai.write_bytes(b"not executed")
            with patch.dict(os.environ, {"FALCOR_BIN": str(runtime), "MOGWAI_EXE": str(mogwai)}):
                _runtime, _mogwai, capture = confirmatory._runtime_paths()
                self.assertEqual(capture, REPO_ROOT / "src" / "research_pipeline" / "data" / "falcor_capture.py")

                config = confirmatory._load_config()
                spec = {
                    "dataset_id": "generation_path_probe",
                    "scene_id": "HFGeometry",
                    "scene_path": "datasets/scenes/hf_geometry_original.pyscene",
                    "sequence_id": "generation_path_probe_frames24_25",
                    "split": "test",
                    "frames": [24, 25],
                    "resolution": [960, 540],
                    "samples_per_pixel_per_seed": 8,
                    "reference_seeds": [101, 202],
                    "input_capture": {"samples_per_pixel": 1, "fixed_seed": 303},
                }

                job = confirmatory._dataset_job(config, spec)
                high_spp_spec = {**spec, "samples_per_pixel_per_seed": 64}
                with self.assertRaisesRegex(ValueError, "no verified accumulated-reference protocol"):
                    confirmatory._dataset_job(config, high_spp_spec)

        implementation = job["generation_implementation"]
        self.assertEqual(job["native_capture_script"], str(capture))
        self.assertEqual(implementation["worker_module"], "src.research_pipeline.data.generation")
        self.assertEqual(implementation["worker_sha256"], generation.generation_implementation(capture)["worker_sha256"])
        self.assertEqual(implementation["native_capture_script_sha256"], generation.generation_implementation(capture)["native_capture_script_sha256"])
        self.assertEqual(job["dataset_catalog"]["path"], "datasets/manifest.yaml")
        self.assertEqual(job["dataset_catalog"]["sha256"], sha256_file(REPO_ROOT / "datasets" / "manifest.yaml"))


if __name__ == "__main__":
    unittest.main()
