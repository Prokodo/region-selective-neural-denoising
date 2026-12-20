import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.research_pipeline import cli as repository_cli
from src.research_pipeline.data.catalog import resolve_path
from src.research_pipeline.publication.reproduction import PACKET
from src.research_pipeline.publication.paths import resolve_packet_path
from tests.support import sha256_file


class PathPortabilityTests(unittest.TestCase):
    def test_publication_paths_resolve_only_explicit_manifest_identities(self):
        canonical = "streaming/tables/high_quality_frame_rows.csv"
        current = PACKET / "streaming/tables/high_quality_frame_rows.csv"
        self.assertEqual(resolve_packet_path(canonical, packet_root = PACKET), current.resolve())
        self.assertEqual(resolve_packet_path(canonical, packet_root = PACKET, expected_sha256 = "aa818fe299421290630771aed0289f9b41ba964bf276fdf609d738837c9147b5"), current.resolve())

        with self.assertRaises(ValueError):
            resolve_packet_path(canonical, packet_root = PACKET, expected_sha256 = "0" * 64)

        with self.assertRaises(FileNotFoundError):
            resolve_packet_path("quality_frame_rows.csv", packet_root = PACKET)

        with self.assertRaises(FileNotFoundError):
            resolve_packet_path("results/unknown_campaign/quality_frame_rows.csv", packet_root = PACKET)

        for alias in (
            "results/extensions/denoising_scene_expansion_12_20261114/geomv2_20261117/"
            "runner/aggregates/denoising_scene_expansion_12_quality_geometry_v2_20261117/"
            "snapshots/quality/fc8e8823e0dc8360/quality_frame_rows.csv",
            "@ORIGINAL_WORKSPACE@/results/extensions/denoising_scene_expansion_12_20261114/"
            "geomv2_20261117/runner/aggregates/denoising_scene_expansion_12_quality_geometry_v2_20261117/"
            "snapshots/quality/fc8e8823e0dc8360/quality_frame_rows.csv",
            "publication/reproducibility/tables/streaming/high_quality_frame_rows.csv",
            "tables\\streaming\\high_quality_frame_rows.csv"
        ):
            with self.subTest(alias = alias), self.assertRaises((FileNotFoundError, ValueError)):
                resolve_packet_path(alias, packet_root = PACKET)

        with self.assertRaises(ValueError):
            resolve_packet_path("../outside.csv", packet_root = PACKET)

    def test_current_worker_ids_dispatch_to_importable_modules(self):
        from src.research_pipeline.workers.dispatch import worker_entrypoint
        current_ids = (
            "src.research_pipeline.workers.streaming",
            "src.research_pipeline.workers.shared_state_oracle",
            "src.research_pipeline.workers.optix_cross",
        )

        for module in current_ids:
            with self.subTest(worker = module):
                self.assertEqual(worker_entrypoint(module), module)
                result = subprocess.run(
                    [sys.executable, "-m", module, "--help"],
                    cwd = repository_cli.ROOT,
                    capture_output = True,
                    text = True,
                    timeout = 30,
                    check = False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

        for historical_id in (
            "src.research_pipeline.streaming_worker",
            "research_pipeline.shared_state_oracle_worker",
            "src.research_pipeline.optix_cross_worker"
        ):
            with self.subTest(worker = historical_id), self.assertRaises(ValueError):
                worker_entrypoint(historical_id)

    def test_new_registry_paths_are_serialized_portably(self):
        from src.research_pipeline.experiments.six_scene.confirmatory import _portable_registry_path

        inside_repo = repository_cli.ROOT / "runs/example/input_manifest.json"
        self.assertEqual(_portable_registry_path(inside_repo), "runs/example/input_manifest.json")
        with tempfile.TemporaryDirectory() as temp:
            external_file = Path(temp).resolve() / "datasets/example/input_manifest.json"
            external_file.parent.mkdir(parents = True)
            external_file.write_text("{}", encoding = "utf-8")
            self.assertEqual(_portable_registry_path(external_file), external_file.as_posix())

    def test_historical_workspace_paths_are_not_runtime_resolved(self):
        token = "@ORIGINAL_WORKSPACE@/results/extensions/historic/summary.json"
        with self.assertRaisesRegex(ValueError, "provenance only"):
            resolve_path(repository_cli.ROOT, token)

    def test_publication_number_builder_accepts_explicit_external_paths(self):
        from src.research_pipeline.publication import build_scene_expansion_numbers as builder

        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp)
            source = workspace / "results" / "archived" / "summary.csv"
            source.parent.mkdir(parents = True)
            source.write_text("value\n1.25\n", encoding = "utf-8")

            expected_sha = sha256_file(source)
            token = "@ORIGINAL_WORKSPACE@/resultsd/summary.csv"
            manifest = {
                "source_aggregates": [{"csv": str(source), "csv_sha256": expected_sha}],
                "outputs_sha256": {str(source): expected_sha},
            }

            aggregates, outputs = builder.source_records(manifest)
            self.assertEqual(aggregates[0]["csv"], source.as_posix())
            self.assertEqual(outputs[0]["path"], source.as_posix())
            self.assertEqual(builder.resolve_input_path(str(source)), source.resolve())
            with self.assertRaisesRegex(ValueError, "provenance only"):
                builder.resolve_input_path(token)

    def test_results_path_resolver_uses_current_archive_layout(self):
        root = repository_cli.ROOT
        summary = resolve_packet_path("streaming/tables/publication_summary.json")
        self.assertEqual(summary, (root / "results/streaming/tables/publication_summary.json").resolve())
        for historical_path in (
            "results/streaming/summary.json",
            "results/streaming/validation/validated_input_counts.csv",
            "results/six_scene_cohort/asset_manifest.json",
            "results/extensions/denoising_extension_six_scene_20261107/summary.json"
        ):
            with self.subTest(path = historical_path), self.assertRaises(FileNotFoundError):
                resolve_packet_path(historical_path)

        with self.assertRaises(ValueError):
            resolve_packet_path("streaming/tables/publication_summary.json", expected_sha256 = "0" * 64)

    def test_current_scene_paths_do_not_resolve_historical_aliases(self):
        root = repository_cli.ROOT
        current = root / "datasets/scenes/dynamic_occlusion_original.pyscene"
        historical = "datasets/scenes/final_extension/dynamic_occlusion.pyscene"

        self.assertEqual(resolve_path(root, "datasets/scenes/dynamic_occlusion_original.pyscene"), current)
        self.assertEqual(resolve_path(root, historical), root / historical)
        self.assertNotEqual(resolve_path(root, historical), current)
        self.assertEqual(
            resolve_path(root, "results/reference_512spp/manifests/dependent_revalidation_lock.json"),
            root / "results/reference_512spp/manifests/dependent_revalidation_lock.json",
        )


if __name__ == "__main__":
    unittest.main()
