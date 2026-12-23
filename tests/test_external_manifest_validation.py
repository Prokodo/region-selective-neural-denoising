import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from src.research_pipeline.publication import orchestration as publication_orchestration
from src.research_pipeline import cli as repository_cli
from src.research_pipeline.experiments.scene_expansion_12 import runner
from src.research_pipeline.core.io import sha256_file
from tests.support import parse_json, read_json, write_json


class StaticManifestValidationTests(unittest.TestCase):
    def test_static_audit_passes_without_external_data_and_reports_unverified_inputs(self):
        with patch.dict(os.environ, {}, clear = True):
            result = runner.static_audit(repository_cli.DEFAULT_CONFIG)

        self.assertEqual(result["status"], "STATIC_CONFIG_READY_UNTESTED")
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["counts"]["primary_trajectories"], 23)
        self.assertEqual(result["counts"]["primary_frame_states"], 368)
        self.assertEqual(result["counts"]["published_trajectories"], 24)
        self.assertEqual(result["counts"]["published_quality_frame_states"], 384)
        self.assertEqual(result["counts"]["published_timing_reporting_states"], 96)

        evidence = result["published_result_evidence"]
        self.assertEqual(evidence["status"], "AGGREGATES_VALIDATED_RAW_INPUTS_NOT_DISTRIBUTED")
        self.assertFalse(evidence["raw_inputs_distributed"])
        self.assertEqual(evidence["quality"]["backfill_frame_ids"], list(range(24, 40)))
        self.assertEqual(evidence["timing"]["backfill_frame_ids"], [33, 34, 37, 39])

        dependencies = {item["dependency"]: item for item in result["unverified_external_dependencies"]}
        self.assertIn(dependencies["RESEARCH_EXISTING_VIEW_MANIFEST"]["status"], {"NOT_CONFIGURED", "MISSING_UNVERIFIED", "PRESENT_NOT_VALIDATED"})
        self.assertNotIn("RESEARCH_EXISTING_LABELS_CSV", dependencies)
        self.assertNotIn("RESEARCH_EXISTING_LABELS_MANIFEST", dependencies)
        self.assertNotIn("feature_predictor.transfer_model", dependencies)
        self.assertIn("distributed six-to-six FeaturePredictor model SHA-256 verified", result["checks"])
        self.assertEqual(dependencies["DynamicOcclusion lateral-pan raw inputs"]["status"], "MISSING_UNVERIFIED")

    def test_external_catalog_is_opt_in_for_document_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            missing = Path(temp) / "missing.json"
            config = {"existing_512spp_view_manifest": str(missing)}

            # Local validation must not require the external catalog.
            self.assertNotIn("existing_512spp_view_manifest", runner._load_documents(config))
            with self.assertRaises(FileNotFoundError):
                runner._load_documents(config, include_external = True)

    def test_missing_local_manifest_remains_a_hard_error(self):
        with tempfile.TemporaryDirectory() as temp:
            missing = Path(temp) / "required.yaml"
            with self.assertRaises(FileNotFoundError):
                runner._load_documents({"dataset_config": missing})

    def test_invalid_local_yaml_and_json_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            invalid_yaml = root / "invalid.yaml"
            invalid_yaml.write_text("value: [unterminated", encoding = "utf-8")
            with self.assertRaises(yaml.YAMLError):
                runner._load_documents({"dataset_config": invalid_yaml})

            invalid_json = root / "invalid.json"
            invalid_json.write_text('{"value": ]}', encoding = "utf-8")
            with self.assertRaises(json.JSONDecodeError):
                runner._load_documents({"dataset_config": invalid_json})

    def test_protocol_parameter_mismatch_is_still_a_static_error(self):
        original = runner._load_documents

        def inconsistent(config, *, include_external = False):
            documents = original(config, include_external = include_external)
            # Do not mutate the manifest used by the baseline audit.
            documents["trajectory_manifest"] = copy.deepcopy(documents["trajectory_manifest"])
            documents["trajectory_manifest"]["camera_cut"]["callback_threshold_frame"] = 31
            return documents

        with patch.dict(os.environ, {}, clear = True):
            baseline = runner.static_audit(repository_cli.DEFAULT_CONFIG)
            with patch.object(runner, "_load_documents", side_effect = inconsistent):
                result = runner.static_audit(repository_cli.DEFAULT_CONFIG)

        self.assertEqual(baseline["status"], "STATIC_CONFIG_READY_UNTESTED")
        self.assertEqual(baseline["errors"], [])

        self.assertEqual(result["status"], "STATIC_CONFIG_INCOMPLETE")
        self.assertTrue(result["errors"])
        self.assertNotEqual(result["errors"], baseline["errors"])

    def test_predictor_protocol_preparation_status_is_not_a_static_requirement(self):
        original = runner._load_documents

        for protocol_status in (None, "PREPARED_UNTESTED", "ARCHIVED_PREPARATION"):
            with self.subTest(protocol_status = protocol_status):

                def with_status(config, *, include_external = False):
                    documents = original(config, include_external = include_external)
                    protocol = copy.deepcopy(documents["predictor_label_protocol"])
                    if protocol_status is None:
                        protocol.pop("status", None)
                    else:
                        protocol["status"] = protocol_status

                    documents["predictor_label_protocol"] = protocol
                    return documents

                with patch.dict(os.environ, {}, clear = True):
                    with patch.object(runner, "_load_documents", side_effect = with_status):
                        result = runner.static_audit(repository_cli.DEFAULT_CONFIG)

                self.assertEqual(result["status"], "STATIC_CONFIG_READY_UNTESTED")
                self.assertEqual(result["errors"], [])


class ExternalInputCatalogTests(unittest.TestCase):
    def make_view_case(
        self, root: Path, *,
        catalog_schema: str | None = None,
        catalog_dataset_id: str = "demo",
        view_dataset_id: str = "demo",
        pinned_hash: str | None = None,
    ) -> tuple[dict, dict, Path, Path]:
        view_root = root / "views"
        view_dir = view_root / "demo"
        view_dir.mkdir(parents = True, exist_ok = True)
        view_path = view_dir / "view_manifest.json"

        # A manifest-only fixture; no rendered images are needed.
        view = {
            "schema": runner.EXISTING_VIEW_MANIFEST_SCHEMA,
            "dataset_id": view_dataset_id,
            "source_manifest_sha256": "a" * 64,
            "frames": [
                {
                    "frame": 24,
                    "state_id": "demo/frame_0024",
                    "combined_spp": 512,
                    "inputs": {},
                    "reference": {},
                },
            ],
            "motion_vector_pattern": "motion.{frame}.exr",
            "source_motion_hashes": {},
        }
        write_json(view_path, view)

        catalog_path = root / "catalog.json"
        catalog = {
            "schema": catalog_schema or runner.EXISTING_VIEW_CATALOG_SCHEMA,
            "experiment_id": runner.EXISTING_VIEW_CATALOG_EXPERIMENT_ID,
            "dataset_count": 1,
            "view_manifest_sha256": {
                catalog_dataset_id: pinned_hash or sha256_file(view_path),
            },
        }
        write_json(catalog_path, catalog)

        config = {
            "existing_512spp_view_root": str(view_root),
            "existing_512spp_view_manifest": str(root / "configured-missing-catalog.json"),
        }
        row = {"dataset_id": "demo", "frames": [24], "source_kind": "existing_512spp_input_view"}
        return config, row, catalog_path, view_path

    def test_external_processing_without_catalog_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            config, row, _, _ = self.make_view_case(Path(temp))
            with (patch.dict(os.environ, {}, clear = True), self.assertRaises(FileNotFoundError)):
                runner.resolve_trajectory(config, row)

    def test_configured_catalog_path_works_without_environment_override(self):
        with tempfile.TemporaryDirectory() as temp:
            config, row, catalog_path, _ = self.make_view_case(Path(temp))
            config["existing_512spp_view_manifest"] = str(catalog_path)
            with patch.dict(os.environ, {}, clear = True):
                entry = runner.resolve_trajectory(config, row)

            self.assertEqual(Path(entry["input_view_catalog"]), catalog_path.resolve())

    def test_external_catalog_schema_is_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            config, row, catalog_path, _ = self.make_view_case(Path(temp), catalog_schema = "wrong_schema")
            with (
                patch.dict(os.environ, {runner.EXISTING_VIEW_CATALOG_ENV: str(catalog_path)}, clear = True),
                self.assertRaisesRegex(ValueError, "Unsupported existing 512-SPP input-view catalog schema"),
            ):
                runner.resolve_trajectory(config, row)

    def test_external_view_manifest_schema_and_identity_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            config, row, catalog_path, view_path = self.make_view_case(Path(temp), view_dataset_id = "other")
            with (
                patch.dict(os.environ, {runner.EXISTING_VIEW_CATALOG_ENV: str(catalog_path)}, clear = True),
                self.assertRaisesRegex(ValueError, "belongs to a different dataset"),
            ):
                runner.resolve_trajectory(config, row)

            # Refresh the catalog hash to isolate schema validation from hash validation.
            view = read_json(view_path)
            view["dataset_id"] = "demo"
            view["schema"] = "wrong_schema"

            write_json(view_path, view)
            catalog = read_json(catalog_path)
            catalog["view_manifest_sha256"]["demo"] = sha256_file(view_path)
            write_json(catalog_path, catalog)
            with (
                patch.dict(os.environ, {runner.EXISTING_VIEW_CATALOG_ENV: str(catalog_path)}, clear = True),
                self.assertRaisesRegex(ValueError, "Unsupported existing 512-SPP input-view manifest schema"),
            ):
                runner.resolve_trajectory(config, row)

    def test_external_view_manifest_hash_must_match_catalog(self):
        with tempfile.TemporaryDirectory() as temp:
            config, row, catalog_path, _ = self.make_view_case(Path(temp), pinned_hash = "0" * 64)
            with (
                patch.dict(os.environ, {runner.EXISTING_VIEW_CATALOG_ENV: str(catalog_path)}, clear = True),
                self.assertRaisesRegex(ValueError, "not pinned by its cohort catalog"),
            ):
                runner.resolve_trajectory(config, row)

    def test_environment_override_drives_loading_fingerprints_and_prepare_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config, row, catalog_path, view_path = self.make_view_case(root)

            # Include every external dataset required by the local protocol.
            local_documents = runner._load_documents(runner.load_configuration(repository_cli.DEFAULT_CONFIG)[0])
            expected_ids = {
                str(item["dataset_id"])
                for item in runner._all_manifest_rows(local_documents["combined_trajectory_manifest"], include_optional = True)
                if item.get("source_kind") == "existing_512spp_input_view"
            }

            catalog = read_json(catalog_path)
            catalog["view_manifest_sha256"].update({item: "a" * 64 for item in expected_ids})
            catalog["dataset_count"] = len(catalog["view_manifest_sha256"])
            catalog["view_manifest_sha256"]["demo"] = sha256_file(view_path)

            write_json(catalog_path, catalog)
            override_path = str(catalog_path.resolve())
            with patch.dict(os.environ, {runner.EXISTING_VIEW_CATALOG_ENV: override_path}, clear = True):
                entry = runner.resolve_trajectory(config, row)
                self.assertEqual(Path(entry["input_view_catalog"]), catalog_path.resolve())

                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(repository_cli._prepare(repository_cli.DEFAULT_CONFIG), 0)

                report = parse_json(output.getvalue())
                self.assertNotIn(
                    "existing_512spp_view_manifest",
                    {item["manifest"] for item in report["missing_full_reproduction_inputs"]},
                )

            # Changing the catalog at the same path must invalidate the fingerprint.
            fingerprint_env = {runner.EXISTING_VIEW_CATALOG_ENV: override_path}

            first = publication_orchestration.environment_fingerprint(repository_cli.DEFAULT_CONFIG, env = fingerprint_env)
            catalog = read_json(catalog_path)
            catalog["view_manifest_sha256"]["demo"] = "b" * 64

            write_json(catalog_path, catalog)
            second = publication_orchestration.environment_fingerprint(repository_cli.DEFAULT_CONFIG, env = fingerprint_env)
            self.assertIn(runner.EXISTING_VIEW_CATALOG_ENV, first["pinned_inputs"])
            self.assertNotEqual(first["fingerprint"], second["fingerprint"])

    def test_packaged_feature_predictor_inputs_are_pinned_without_workspace_overrides(self):
        with patch.dict(os.environ, {}, clear = True):
            fingerprint = publication_orchestration.environment_fingerprint(
                repository_cli.DEFAULT_CONFIG,
                env = {},
            )
            missing = publication_orchestration.check_execution_dependencies(
                repository_cli.DEFAULT_CONFIG,
                env = {},
                which = lambda _name: None,
            )

        config, _ = runner.load_configuration(repository_cli.DEFAULT_CONFIG)
        feature_predictor = config["feature_predictor"]
        self.assertEqual(
            fingerprint["pinned_inputs"]["RESEARCH_EXISTING_LABELS_CSV"],
            feature_predictor["existing_training_labels_sha256"],
        )
        self.assertEqual(
            fingerprint["pinned_inputs"]["RESEARCH_EXISTING_LABELS_MANIFEST"],
            feature_predictor["existing_training_manifest_sha256"],
        )
        missing_dependencies = {item["dependency"] for item in missing}
        self.assertNotIn("RESEARCH_EXISTING_LABELS_CSV", missing_dependencies)
        self.assertNotIn("RESEARCH_EXISTING_LABELS_MANIFEST", missing_dependencies)

    def test_preflight_rejects_invalid_catalog_before_any_gpu_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config, _, catalog_path, _ = self.make_view_case(root, catalog_schema = "not-supported")

            environment = {
                runner.EXISTING_VIEW_CATALOG_ENV: str(catalog_path),
                "RESEARCH_EXISTING_VIEW_ROOT": config["existing_512spp_view_root"],
            }

            missing = publication_orchestration.check_execution_dependencies(
                repository_cli.DEFAULT_CONFIG,
                env = environment,
                which = lambda _name: None,
            )
            catalog_errors = [
                item["reason"] for item in missing
                if item["dependency"] == runner.EXISTING_VIEW_CATALOG_ENV
            ]
            self.assertTrue(
                any("Unsupported existing 512-SPP input-view catalog schema" in reason for reason in catalog_errors),
                catalog_errors,
            )

            # Guard against accidental stage execution if preflight fails to block.
            executor = Mock()
            run_root = root / "campaign-runs"
            with (
                patch.dict(os.environ, environment, clear = True),
                patch.object(publication_orchestration, "RUNS_ROOT", run_root),
            ):
                report = publication_orchestration.execute_campaign(
                    repository_cli.DEFAULT_CONFIG,
                    "invalid_catalog",
                    executor = executor,
                )

            self.assertEqual(report["status"], "BLOCKED_BEFORE_EXECUTION")
            self.assertFalse(report["gpu_work_started"])
            self.assertFalse(report["writes_performed"])
            executor.assert_not_called()
            self.assertFalse((run_root / "invalid_catalog").exists())

    def test_changed_external_catalog_refuses_campaign_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            catalog_path = root / "catalog.json"
            write_json(catalog_path, {
                "schema": runner.EXISTING_VIEW_CATALOG_SCHEMA,
                "experiment_id": runner.EXISTING_VIEW_CATALOG_EXPERIMENT_ID,
                "dataset_count": 1,
                "view_manifest_sha256": {"demo": "a" * 64},
            })

            environment = {runner.EXISTING_VIEW_CATALOG_ENV: str(catalog_path)}
            fingerprint = publication_orchestration.environment_fingerprint(repository_cli.DEFAULT_CONFIG, env = environment)

            runs_root = root / "runs"
            run_id = "catalog_resume"
            state_path = runs_root / run_id / "manifests" / "campaign_state.json"
            state_path.parent.mkdir(parents = True)
            write_json(state_path, {
                "schema": publication_orchestration.SCHEMA,
                "fingerprint": fingerprint,
            })

            # Modify the external catalog after recording the original fingerprint.
            catalog = read_json(catalog_path)
            catalog["view_manifest_sha256"]["demo"] = "b" * 64
            write_json(catalog_path, catalog)

            executor = Mock()
            with (
                patch.dict(os.environ, environment, clear = True),
                patch.object(publication_orchestration, "RUNS_ROOT", runs_root),
            ):
                with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                    publication_orchestration.execute_campaign(
                        repository_cli.DEFAULT_CONFIG,
                        run_id,
                        resume = True,
                        executor = executor,
                        dependency_checker = lambda _config: [],
                    )

            executor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
