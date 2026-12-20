import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.research_pipeline.core import reporting as core_reporting
from src.research_pipeline.publication import reporting
from tests.support import sha256_file, write_json


def _manifest_entry() -> dict:
    return {
        "scene_id": "Arcade",
        "sequence_id": "camera_cut",
        "resolution": [960, 540],
        "reference_kind": "proxy",
    }


class ReportingContractTests(unittest.TestCase):
    def test_reporting_uses_current_diagnostics_and_saved_dataset_manifest_entry(self):
        entry = _manifest_entry()
        metadata = {
            "dataset": {
                "scene_id": "Arcade",
                "sequence_id": "camera_cut",
                "reference_kind": "proxy",
                "manifest_entry": entry,
            },
        }
        diagnostics, datasets = reporting._load_reporting_context(
            {"dataset_id": "arcade_camera_cut"}, metadata,
            {"independent_reference_available": False},
        )

        self.assertEqual(diagnostics["schema"], "research_diagnostics_config_v1")
        self.assertEqual(diagnostics["leave_one_scene_out"]["scenes"], ["Arcade", "Bunny", "CornellBox"])
        self.assertEqual(datasets["arcade_camera_cut"]["resolution"], [960, 540])
        self.assertFalse(datasets["arcade_camera_cut"]["independent_reference_available"])
        # The supplied manifest entry must remain unchanged by context loading.
        self.assertNotIn("independent_reference_available", entry)

    def test_build_tables_uses_current_reporting_context_without_global_manifest(self):
        entry = _manifest_entry()
        metadata = {
            "dataset": {
                "scene_id": "Arcade",
                "sequence_id": "camera_cut",
                "reference_kind": "proxy",
                "manifest_entry": entry,
            },
        }
        validation = {
            "status": "VALID_PROXY_ONLY",
            "scene_id": "Arcade",
            "sequence_id": "camera_cut",
            "reference_kind": "proxy",
            "independent_reference_available": False,
            "frames": [{"files": {"color": {"resolution": [960, 540]}}}],
        }
        config = {
            "dataset_id": "arcade_camera_cut",
            "regions": {"crop_width": 160, "crop_height": 160, "halo_each_side": 48},
        }

        with tempfile.TemporaryDirectory() as temp:
            exp_dir = Path(temp) / "experiment"
            (exp_dir / "checkpoints").mkdir(parents = True)
            # An empty checkpoint exercises reporting without completed experimental units.
            write_json(exp_dir / "checkpoints" / "run_state.json", {"units": {}})
            result = reporting._build_tables(exp_dir, config, metadata, validation, {})

            self.assertEqual(result["profiles"], [])
            self.assertEqual(result["policy_records"], [])
            self.assertEqual(result["oracle_diagnostics"]["oracle_gain_diagnostic_rows"], [])

            loso_table = exp_dir / "tables" / "loso_scene_summary.csv"
            self.assertEqual(loso_table.read_bytes(), b"")
            self.assertIn("No valid rows", loso_table.with_suffix(".tex").read_text(encoding = "utf-8"))

    def test_report_tables_refuse_unrecorded_dataset_ids(self):
        entry = _manifest_entry()
        metadata = {"dataset": {"manifest_entry": entry}}
        validation = {"independent_reference_available": False}

        with tempfile.TemporaryDirectory() as temp:
            exp_dir = Path(temp) / "experiment"
            (exp_dir / "checkpoints").mkdir(parents = True)
            record_path = exp_dir / "profile_record.json"
            write_json(record_path, {"dataset_id": "unrecorded"})

            # Use a valid record checksum to isolate dataset identity validation.
            state = {
                "units": {
                    "gpu_profiling:unit": {
                        "latest_attempt_id": "attempt-1",
                        "attempts": [
                            {
                                "attempt_id": "attempt-1",
                                "integrity_status": "COMPLETE",
                                "artifact_sha256": {},
                                "record_path": str(record_path),
                                "record_sha256": sha256_file(record_path),
                            },
                        ],
                    },
                },
            }

            write_json(exp_dir / "checkpoints" / "run_state.json", state)
            with self.assertRaisesRegex(ValueError, r"\bunrecorded\b"):
                reporting._build_tables(
                    exp_dir,
                    {
                        "dataset_id": "arcade_camera_cut",
                        "regions": {"crop_width": 160, "crop_height": 160, "halo_each_side": 48},
                    },
                    metadata, validation, {},
                )

    def test_reporting_refuses_to_infer_an_unrecorded_dataset_manifest(self):
        with self.assertRaisesRegex(ValueError, "manifest_entry"):
            reporting._load_reporting_context(
                {"dataset_id": "missing"}, {},
                {"independent_reference_available": False},
            )

    def test_legacy_report_uses_frozen_dataset_entry_without_global_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            exp_dir = root / "results" / "saved_run"
            (exp_dir / "checkpoints").mkdir(parents = True)
            # Reconstruct a saved run without relying on a global dataset manifest.
            entry = _manifest_entry()
            entry["input_dir"] = "external/data"
            write_json(exp_dir / "metadata.json", {
                "schema": "research_experiment_metadata_v1",
                "overall_status": "COMPLETE",
                "dataset": {
                    "manifest_entry": entry,
                },
            })

            (exp_dir / "config.yaml").write_text("config", encoding = "utf-8")
            write_json(exp_dir / "checkpoints" / "run_state.json", {"phases": {}})
            config = {
                "dataset_id": "arcade_camera_cut",
                "gpu_profile": {"frame": 1},
                "sequence": {"frames": [1]},
                "predictor": {"enabled": False},
            }

            report = {"figures": [], "warnings": []}
            validation = {"status": "VALID_PROXY_ONLY", "independent_reference_available": False}
            # Test how report_only passes saved inputs to validation and reporting.
            with (
                patch("src.research_pipeline.core.reporting.ROOT", root),
                patch("src.research_pipeline.core.reporting.load_yaml", return_value = config) as load_yaml,
                patch("src.research_pipeline.core.reporting.validate_dataset", return_value = validation) as validate,
                patch("src.research_pipeline.core.reporting.generate_reports", return_value = report) as generate,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code, result = core_reporting.report_only("saved_run")

        self.assertEqual(code, 0)
        self.assertIs(result, report)
        load_yaml.assert_called_once_with(exp_dir / "config.yaml")
        validate.assert_called_once_with(root, {
            "scene_id": "Arcade",
            "sequence_id": "camera_cut",
            "resolution": [960, 540],
            "input_dir": "external/data",
            "reference_kind": "proxy",
        }, [1])

        # Preserve the existing two-call contract of the legacy reporting workflow.
        self.assertEqual(generate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
