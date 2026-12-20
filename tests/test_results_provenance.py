import json
import tempfile
import unittest
from pathlib import Path, PurePosixPath

from src.research_pipeline import cli as repository_cli
from src.research_pipeline.experiments.backend_timing.controlled import _detail_csv_fields
from src.research_pipeline.publication.reproduction import PACKET
from tests.support import read_csv_rows, read_json, sha256_file, write_json


class ResultsProvenanceTests(unittest.TestCase):
    def test_result_archive_uses_consistent_domain_and_artifact_folders(self):
        manifest = read_json(PACKET / "manifest.json")
        rows = manifest["files"]

        paths = {row["path"] for row in rows}
        self.assertEqual(len(paths), len(rows))
        self.assertEqual(len(rows), 402)

        for row in rows:
            relative = PurePosixPath(row["path"])
            self.assertFalse(relative.is_absolute(), row["path"])
            self.assertNotIn("..", relative.parts, row["path"])
            self.assertNotIn("\\", row["path"], row["path"])
            self.assertGreater(len(relative.parts), 1, row["path"])
            self.assertIn(relative.parts[1], {"tables", "manifests", "models", "figures"}, row["path"])

            path = PACKET.joinpath(*relative.parts)
            with self.subTest(path = row["path"]):
                self.assertTrue(path.is_file(), row["path"])
                self.assertEqual(path.stat().st_size, row["bytes"], row["path"])
                self.assertEqual(sha256_file(path), row["sha256"], row["path"])

        self.assertIn("six_scene_cohort/manifests/asset_manifest.json", paths)
        self.assertIn("streaming/tables/publication_summary.json", paths)
        self.assertIn("streaming/tables/validated_input_counts.csv", paths)
        self.assertFalse(any(path.startswith((
            "streaming/summary.json", "streaming/validation/",
            "six_scene_cohort/asset_manifest.json"
        )) for path in paths))

    def test_feature_predictor_label_provenance_separates_source_and_package_hashes(self):
        from src.research_pipeline.reference.impact_revalidation import _training_label_provenance

        provenance = _training_label_provenance()
        root = repository_cli.ROOT
        checkpoint_manifest = read_json(root / "results/feature_predictor/manifests/six_scene_transfer_models.json")
        package_manifest = read_json(root / "results/manifest.json")

        manifest_path = "results/feature_predictor/manifests/six_scene_transfer_models.json"
        manifest_record = next(row for row in package_manifest["files"] if f"results/{row['path']}" == manifest_path)

        self.assertEqual(provenance["checkpoint_manifest_sha256"], sha256_file(root / manifest_path))
        self.assertEqual(provenance["checkpoint_manifest_source_sha256"], manifest_record["source_sha256"])

        labels_csv = root / "results/feature_predictor/models/six_scene_transfer/training_labels_all_scenes.csv"
        self.assertEqual(provenance["historical_source_sha256"], checkpoint_manifest["labels_csv_sha256"])
        self.assertEqual(provenance["distributed_package_sha256"], sha256_file(labels_csv))
        self.assertNotEqual(provenance["historical_source_sha256"], provenance["distributed_package_sha256"])

    def test_published_result_tables_omit_only_duplicate_attempt_paths(self):
        root = repository_cli.ROOT
        process_table = root / "results/backend_timing/tables/cross_backend/process_level_timing.csv"
        process_fields, process_rows = read_csv_rows(process_table)

        self.assertNotIn("summary_path", process_fields)
        self.assertTrue({"backend", "dataset_id", "replicate", "configuration", "summary_sha256", "unit_fingerprint"}.issubset(process_fields))
        self.assertEqual(len(process_rows), 240)
        canonical_source_tables = (
            "results/six_scene_cohort/tables/quality_frame_samples.csv",
            "results/six_scene_cohort/tables/streaming_timing_samples.csv",
        )

        for relative in canonical_source_tables:
            with self.subTest(path = relative):
                fields, rows = read_csv_rows(root / relative)

            self.assertNotIn("source_attempt", fields)
            self.assertIn("source_summary", fields)
            self.assertIn("source_summary_sha256", fields)
            for row in rows:
                source_summary = row.get("source_summary", "")
                if source_summary:
                    self.assertEqual(source_summary, f"source-sha256:{row['source_summary_sha256']}", relative)

        source_maps = {}
        for relative in canonical_source_tables:
            _, rows = read_csv_rows(root / relative)

            by_hash = {}
            for row in rows:
                digest = row.get("source_summary_sha256", "")
                source = row.get("source_summary", "")
                if digest and source:
                    by_hash.setdefault(digest, set()).add(source)

            self.assertTrue(by_hash)
            self.assertTrue(all(len(paths) == 1 for paths in by_hash.values()), relative)
            source_maps[relative] = by_hash

        pathless_source_tables = {
            "results/denoiser_comparison/tables/cross_denoiser_paired_frame_quality.csv": "results/six_scene_cohort/tables/quality_frame_samples.csv",
            "results/denoiser_comparison/tables/oidn_source_quality_samples.csv": "results/six_scene_cohort/tables/quality_frame_samples.csv",
            "results/denoiser_comparison/tables/oidn_source_timing_samples.csv": "results/six_scene_cohort/tables/streaming_timing_samples.csv",
            "results/six_scene_cohort/tables/long_control_quality_time_series.csv": "results/six_scene_cohort/tables/quality_frame_samples.csv",
        }
        for relative, canonical in pathless_source_tables.items():
            with self.subTest(path = relative):
                fields, rows = read_csv_rows(root / relative)

            self.assertNotIn("source_summary", fields, relative)
            self.assertIn("source_summary_sha256", fields, relative)
            for row in rows:
                digest = row.get("source_summary_sha256", "")
                if digest:
                    paths = source_maps[canonical].get(digest, set())
                    self.assertEqual(len(paths), 1, (relative, digest))

        self.assertNotIn("summary_path", _detail_csv_fields({"summary_path": "private", "summary_sha256": "a"}))
        self.assertIn("summary_sha256", _detail_csv_fields({"summary_path": "private", "summary_sha256": "a"}))
        redundant_path_columns = {
            "results/denoiser_comparison/tables/cross_denoiser_paired_frame_quality.csv": {"process_summary", "reference_path"},
            "results/denoiser_comparison/tables/optix_policy_actions.csv": {"process_summary"},
            "results/denoiser_comparison/tables/optix_streaming_timing_samples.csv": {"process_summary"},
            "results/reference_512spp/tables/optix_quality_revalidation/optix_quality_512spp.csv": {"reference_path", "denoised_image_path"},
            "results/reference_512spp/tables/optix_quality_revalidation/source_manifest.csv": {"reference_path", "image_path"},
            "results/reference_512spp/tables/reference_sensitivity/saved_image_reference_sensitivity.csv": {"reference_path", "denoised_image_path"},
            "results/reference_512spp/tables/aggregation_sources_512spp.csv": {"path"},
            "results/reference_512spp/tables/matched_decomposition_sample_512spp.csv": {"reference_path", "source_npz"},
        }

        for relative, omitted in redundant_path_columns.items():
            with self.subTest(path = relative):
                fields, rows = read_csv_rows(root / relative)

            self.assertTrue(omitted.isdisjoint(fields), relative)
            for field in omitted:
                digest_field = field.replace("_path", "_sha256").replace("source_npz", "source_npz_sha256")
                if digest_field in fields:
                    self.assertTrue(all(row.get(digest_field) for row in rows), relative)

        optix_sequence = root / "results/denoiser_comparison/tables/optix_sequence_quality_samples.csv"
        fields, _ = read_csv_rows(optix_sequence)
        self.assertIn("process_summary", fields)
        self.assertIn("reference_path", fields)

    def test_archived_backend_timing_run_records_use_unit_keys(self):
        root = repository_cli.ROOT
        order_path = root / "results/backend_timing/manifests/run_order.json"
        aggregate_path = root / "results/backend_timing/manifests/aggregate_manifest.json"

        order = read_json(order_path)
        aggregate = read_json(aggregate_path)
        self.assertEqual(order["schema"], "controlled_backend_timing_order_v2")
        self.assertTrue(order["process_root"].startswith("source-id:"))
        self.assertEqual(len(order["units"]), 150)
        self.assertEqual([row["order_index"] for row in order["units"]], list(range(1, 151)))
        self.assertEqual(len({row["unit_key"] for row in order["units"]}), 150)

        for row in order["units"]:
            self.assertNotIn("job_path", row)
            self.assertNotIn("worker_path", row)
            self.assertTrue(row["worker_module"])
            self.assertRegex(row["worker_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(row["job_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(row["unit_fingerprint"], r"^[0-9a-f]{64}$")

        self.assertEqual(aggregate["expected_units"], 150)
        self.assertEqual(aggregate["valid_units"], 150)
        self.assertEqual(aggregate["process_level_rows"], 240)
        self.assertNotIn("D:\\nesearch", json.dumps(order) + json.dumps(aggregate))

    def test_oracle_cross_reference_plan_and_summary_use_public_paths(self):
        root = repository_cli.ROOT
        plan_path = root / "results/oracle/manifests/reference_512spp/oracle_cross_reference/plan.json"
        summary_path = root / "results/oracle/manifests/reference_512spp/oracle_cross_reference/summary.json"
        actions_path = root / "results/oracle/tables/reference_512spp/oracle_cross_reference/cross_reference_oracle_actions.csv"

        plan = read_json(plan_path)
        summary = read_json(summary_path)
        self.assertEqual(summary["rows"], 1620)
        self.assertEqual(summary["datasets"], 6)
        self.assertEqual(summary["csv_sha256"], sha256_file(actions_path))

        jobs = plan["jobs"]
        self.assertEqual(len(jobs), 12)
        self.assertEqual({row["batch"] for row in jobs}, {"A", "B"})
        self.assertEqual({row["dataset_id"] for row in jobs}, {
            "arcade_camera_cut_independent_128spp", "arcade_lateral_pan_independent_128spp",
            "bunny_camera_cut_independent_128spp", "bunny_lateral_pan_independent_128spp",
            "cornell_box_camera_cut_independent_128spp", "cornell_box_lateral_pan_independent_128spp",
        })
        self.assertNotIn("D:\\nesearch", json.dumps(plan) + json.dumps(summary))

    def test_distributed_path_metadata_uses_current_hashes_and_explicit_external_roots(self):
        root = repository_cli.ROOT
        aggregate_path = root / "results/backend_timing/manifests/aggregate_manifest.json"

        aggregate = read_json(aggregate_path)
        process_csv = root / "results/backend_timing/tables/cross_backend/process_level_timing.csv"
        self.assertEqual(aggregate["process_level_csv_sha256"], sha256_file(process_csv))

        registry_path = root / "results/six_scene_cohort/manifests/dataset_registry.json"
        registry = read_json(registry_path)
        source_id_count = 0
        for entry in registry["datasets"].values():
            for field in ("input_dir", "input_manifest", "motion_vector_pattern"):
                value = entry[field]
                if value.startswith(("source-id:", "source-sha256:")):
                    source_id_count += 1
                self.assertFalse(value.lower().startswith("d:\\nesearch\\"))

        self.assertEqual(source_id_count, 18)
        distributed_hash = sha256_file(registry_path)
        report = read_json(root / "results/six_scene_cohort/manifests/experiment_manifest.json")

        self.assertEqual(report["data_registry_sha256"], "9aa17eb1df5ced53866fad466be5f6bef04e399783f1e66bb18889859ebf9670")
        self.assertEqual(report["distributed_data_registry_sha256"], distributed_hash)

        package_manifest = read_json(root / "results/manifest.json")
        package_records = {row["path"]: row for row in package_manifest["files"]}
        for relative in (
            "backend_timing/manifests/run_order.json",
            "backend_timing/manifests/aggregate_manifest.json",
            "six_scene_cohort/manifests/asset_manifest.json",
            "six_scene_cohort/manifests/dataset_registry.json",
            "six_scene_cohort/manifests/experiment_manifest.json",
            "oracle/manifests/reference_512spp/oracle_cross_reference/plan.json",
            "oracle/manifests/reference_512spp/oracle_cross_reference/summary.json",
            "streaming/tables/publication_summary.json",
            "streaming/tables/validated_input_counts.csv",
        ):
            path = root / "results" / relative
            record = package_records[relative]
            self.assertEqual(record["sha256"], sha256_file(path), relative)
            self.assertEqual(record["bytes"], path.stat().st_size, relative)
            self.assertRegex(record["source_sha256"], r"^[0-9a-f]{64}$", relative)
            self.assertGreater(record["source_bytes"], 0, relative)

    def test_backend_timing_records_unavailable_historical_oidn_worker(self):
        root = repository_cli.ROOT
        aggregate = read_json(root / "results/backend_timing/manifests/aggregate_manifest.json")

        provenance = aggregate["oidn_worker_provenance"]
        order = read_json(root / "results/backend_timing/manifests/run_order.json")
        process_csv = root / "results/backend_timing/tables/cross_backend/process_level_timing.csv"
        trajectory_csv = root / "results/backend_timing/tables/cross_backend/trajectory_timing_summary.csv"

        oidn_units = [row for row in order["units"] if row["backend"] == "OIDN"]
        self.assertEqual(len(oidn_units), 120)
        self.assertEqual({row["worker_module"] for row in oidn_units}, {"src.research_pipeline.streaming_worker"})

        historical_hashes = {row["worker_sha256"] for row in oidn_units}
        self.assertEqual(historical_hashes, {provenance["historical_sha256"]})
        self.assertEqual(provenance["process_units"], 120)
        self.assertEqual(aggregate["valid_units"], aggregate["expected_units"])
        self.assertEqual(aggregate["process_level_rows"], 240)
        self.assertEqual(aggregate["trajectory_summary_rows"], 24)
        self.assertEqual(aggregate["process_level_csv_sha256"], sha256_file(process_csv))
        self.assertEqual(aggregate["trajectory_summary_sha256"], sha256_file(trajectory_csv))
        self.assertTrue(provenance["historical_source_id"].startswith("source-id:"))
        self.assertFalse(provenance["historical_source_included"])
        self.assertNotIn("status", aggregate)
        self.assertNotIn("search_scope", provenance)
        self.assertNotIn("note", provenance)
        self.assertNotIn("checked_utc", provenance)

    def test_final_scientific_analysis_uses_hash_locked_packet_inputs(self):
        from src.research_pipeline.publication import scientific_analysis as final_scientific_analysis

        manifest = read_json(final_scientific_analysis.ANALYSIS_MANIFEST)
        packet_manifest = read_json(PACKET / "manifest.json")

        analysis_record = next(row for row in packet_manifest["files"] if row["path"] == "streaming/manifests/analysis_manifest.json")
        data, hashes = final_scientific_analysis.load_inputs()

        self.assertEqual(manifest["status"], "COMPLETE")
        self.assertEqual(sha256_file(final_scientific_analysis.ANALYSIS_MANIFEST), analysis_record["sha256"])
        self.assertEqual(set(data), set(final_scientific_analysis.SNAPSHOTS))
        self.assertEqual(set(hashes), set(data))
        for key, rows in data.items():
            self.assertEqual(hashes[key], manifest["input_aggregate_sha256"][key])
            self.assertTrue(rows)

    def test_scene_analysis_accepts_content_addressed_aggregate_only(self):
        from src.research_pipeline.experiments.scene_expansion_12.analysis import _load_validated_aggregate

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            aggregate_root = root / "runner" / "aggregates" / "example"
            aggregate_root.mkdir(parents = True)

            legacy_csv = aggregate_root / "frame_rows.csv"
            legacy_csv.write_text("trajectory_id,frame\ntraj,1\n", encoding = "utf-8")
            legacy_manifest = {
                "status": "COMPLETE", "experiment_id": "example", "experiment_kind": "quality",
                "frame_rows_csv": legacy_csv.name, "frame_rows_sha256": sha256_file(legacy_csv),
                "frame_row_count": 1,
            }
            write_json(aggregate_root / "aggregate_manifest.json", legacy_manifest)
            self.assertIsNone(_load_validated_aggregate(root, "example", "quality"))

            snapshot_dir = aggregate_root / "snapshots" / "quality" / "abc123"
            snapshot_dir.mkdir(parents = True)
            snapshot_csv = snapshot_dir / "quality_frame_rows.csv"
            snapshot_csv.write_text("trajectory_id,frame\ntraj,1\n", encoding = "utf-8")
            snapshot_manifest = {
                **legacy_manifest,
                "frame_rows_csv": snapshot_csv.name,
                "frame_rows_sha256": sha256_file(snapshot_csv),
                "validated_unit_count": 1,
                "created_utc": "2026-01-01T00:00:00Z",
            }
            write_json(snapshot_dir / "aggregate_manifest.json", snapshot_manifest)

            rows, provenance = _load_validated_aggregate(root, "example", "quality")
            self.assertEqual(rows, [{"trajectory_id": "traj", "frame": "1"}])
            self.assertEqual(Path(provenance["manifest"]), snapshot_dir / "aggregate_manifest.json")
            self.assertEqual(provenance["status"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
