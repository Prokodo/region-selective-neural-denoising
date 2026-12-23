import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.research_pipeline import cli as repository_cli
from src.research_pipeline.data.scene_integrity import (
    _read_scene_registry_record,
    verify_registered_historical_scene,
)
from tests.support import sha256_file, write_json


class ReferenceRevalidationTests(unittest.TestCase):
    def test_reference_revalidation_resume_still_requires_raw_scene_hash(self):
        from src.research_pipeline.reference import revalidation as reference_revalidation

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene = root / "dynamic_occlusion.pyscene"
            scene.write_text("value = 'same AST'\n", encoding = "utf-8")
            source_paths = {}
            for name in ("manifest", "generation", "complete", "capture"):
                path = root / f"{name}.json"
                write_json(path, {}, trailing_newline = True)
                source_paths[name] = path

            dataset = {
                "manifest_path": str(source_paths["manifest"]),
                "manifest_sha256": sha256_file(source_paths["manifest"]),
                "generation_started_path": str(source_paths["generation"]),
                "generation_started_sha256": sha256_file(source_paths["generation"]),
                "generation_complete_path": str(source_paths["complete"]),
                "generation_complete_sha256": sha256_file(source_paths["complete"]),
                "capture_config_path": str(source_paths["capture"]),
                "capture_config_sha256": sha256_file(source_paths["capture"]),
                "scene_path": str(scene), "scene_sha256": sha256_file(scene),
            }
            provenance = root / "confirmatory_manifest.json"
            write_json(provenance, {}, trailing_newline = True)
            code_dependency = root / "scene_integrity.py"
            code_dependency.write_text("def validate(): return True\n", encoding = "utf-8")
            plan_path, lock_path = root / "plan.json", root / "lock.json"
            plan = {
                "design_fingerprint": "fixture", "plan": {
                    "datasets": [dataset],
                    "provenance_files": [{"path": str(provenance), "sha256": sha256_file(provenance)}],
                    "code_hashes": {str(code_dependency): sha256_file(code_dependency)},
                }
            }
            with (
                patch.object(reference_revalidation, "PLAN_PATH", plan_path),
                patch.object(reference_revalidation, "LOCK_PATH", lock_path),
            ):
                write_json(plan_path, plan, trailing_newline = True)
                write_json(lock_path, {
                    "status": "LOCKED_BEFORE_RENDER",
                    "design_fingerprint": "fixture",
                    "plan_sha256": sha256_file(plan_path),
                }, trailing_newline = True)
                reference_revalidation._load_locked_plan()

                scene.write_text(scene.read_text(encoding = "utf-8") + "# harmless comment\n", encoding = "utf-8")
                with self.assertRaisesRegex(ValueError, "Locked source changed after planning"):
                    reference_revalidation._load_locked_plan()

                scene.write_text("value = 'same AST'\n", encoding = "utf-8")
                write_json(provenance, {"changed": True}, trailing_newline = True)
                with self.assertRaisesRegex(ValueError, "Locked provenance input changed after planning"):
                    reference_revalidation._load_locked_plan()

                write_json(provenance, {}, trailing_newline = True)
                code_dependency.write_text("def validate(): return False\n", encoding = "utf-8")
                with self.assertRaisesRegex(ValueError, "Locked code dependency changed after planning"):
                    reference_revalidation._load_locked_plan()

    def test_reference_revalidation_reports_ast_compatibility_without_claiming_exact_reproduction(self):
        from src.research_pipeline.reference import revalidation as reference_revalidation

        root = repository_cli.ROOT
        source = _read_scene_registry_record("original_geometry.dynamic_occlusion")
        row = {
            "scene_identity": "original_geometry.dynamic_occlusion",
            "path": source["path"],
            "historical_sha256": source["historical_source_sha256"],
            "historical_ast_sha256": source["historical_source_ast_sha256"],
            "ast_sha256": source["current_ast_sha256"],
        }

        original = (root / row["path"]).read_text(encoding = "utf-8")
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp)
            dataset_dir = fixture / "dataset"
            dataset_dir.mkdir()

            scene = fixture / "dynamic_occlusion_original.pyscene"
            scene.write_text(original + "\n# formatting-only fixture edit\n", encoding = "utf-8")
            capture_config = fixture / "capture.json"
            write_json(capture_config, {"scene_path": str(scene)})
            write_json(dataset_dir / "input_manifest.json", {
                "dataset_id": "fixture_dataset", "scene_id": "DynamicOcclusion",
            })
            write_json(dataset_dir / "generation_started.json", {
                "source_capture_config": str(capture_config),
                "generation_spec": {"scene_sha256": row["historical_sha256"]},
            })

            write_json(dataset_dir / "generation_complete.json", {}, trailing_newline = True)
            with patch(
                "src.research_pipeline.data.generation.validate_existing_dataset",
                return_value = {"status": "VALID"},
            ):
                result = reference_revalidation._validate_source_dataset("fixture_dataset", dataset_dir)

        self.assertEqual(
            result["scene_source_validation"]["status"],
            "AST_EQUIVALENT_SOURCE_BYTES_CHANGED",
        )
        self.assertFalse(result["scene_source_validation"]["exact_byte_reproduction"])
        self.assertFalse(result["scene_source_validation"]["render_equivalence_proven"])

        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            verify_registered_historical_scene(
                root / row["path"], row["scene_identity"],
                historical_sha256 = row["historical_sha256"], dataset_scene_id = "HFGeometry")

    def test_static_audit_rejects_retired_experiment_identifiers(self):
        from src.research_pipeline.experiments.scene_expansion_12 import runner as scene_expansion_12_runner
        current = repository_cli.ROOT / "configs/benchmark/runner.yaml"
        original = current.read_text(encoding = "utf-8")

        needle = "input_and_reference: geometry_v2_revalidation"
        self.assertIn(needle, original)
        changed = original.replace(
            needle,
            "input_and_reference: denoising_geometry_v2_revalidation_20261117",
            1,
        )

        with tempfile.TemporaryDirectory() as temp:
            candidate = Path(temp) / "runner.yaml"
            candidate.write_text(changed, encoding = "utf-8")
            result = scene_expansion_12_runner.static_audit(candidate)

        self.assertEqual(result["status"], "STATIC_CONFIG_INCOMPLETE")
        self.assertTrue(
            any("experiments.input_and_reference must use current identifier" in error
                for error in result["errors"]),
            result["errors"],
        )

    def test_six_scene_extension_runs_are_separate_from_archives(self):
        from src.research_pipeline.experiments.six_scene.confirmatory import _load_config, _output_root

        output = _output_root(_load_config())
        self.assertEqual(output.relative_to(repository_cli.ROOT).as_posix(), "runs/six_scene_extension/denoising_extension_six_scene_20261107",)
        self.assertNotEqual(output, repository_cli.ROOT / "results/six_scene_cohort")

    def test_six_scene_extension_uses_current_config_identity(self):
        from src.research_pipeline.experiments.six_scene.confirmatory import (
            CONFIG_PATH,
            SCENE_ASSET_PATH,
            _design_fingerprint,
            _current_scene_source,
            _load_config,
            _rooted,
            _sequence_specs,
        )

        root = repository_cli.ROOT
        config = _load_config()
        fingerprint = _design_fingerprint(config)

        self.assertEqual(len(fingerprint), 64)
        self.assertEqual(fingerprint, _design_fingerprint(config))
        self.assertTrue(CONFIG_PATH.is_file())
        self.assertNotIn("protocol", config["experiment"])
        self.assertNotEqual(fingerprint, "4fc31e4b0aac3791f79233ecd8be3120d5c64fa1c46330adfb80cc0a88a4b81b")
        self.assertNotIn("protocol_lock", config["experiment"])
        self.assertTrue(all("rationale" not in scene for scene in config["scenes"]["new"]))
        self.assertNotIn("stop_after_frozen_matrix", config["reporting"])
        self.assertEqual(len(sha256_file(CONFIG_PATH)), 64)
        self.assertEqual(SCENE_ASSET_PATH, root / "datasets/scenes/assets/procedural_environment.hdr")
        self.assertTrue(SCENE_ASSET_PATH.is_file())

        for scene in config["scenes"]["new"]:
            with self.subTest(scene = scene["scene_id"]):
                self.assertTrue(scene["source"].startswith("datasets/scenes/final_extension/"))
                current_path = _current_scene_source(scene)
                self.assertEqual(current_path.parent, root / "datasets/scenes")
                self.assertTrue(current_path.name.endswith("_original.pyscene"))
                self.assertTrue(current_path.is_file())
                self.assertNotEqual(_rooted(scene["source"]), current_path)

        sources = {scene["scene_id"]: _current_scene_source(scene) for scene in config["scenes"]["new"]}
        for spec in _sequence_specs(config):
            self.assertEqual(Path(spec["scene_path"]), sources[spec["scene_id"]])


if __name__ == "__main__":
    unittest.main()
