import importlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest.mock import patch

from src.research_pipeline import cli as repository_cli
from src.research_pipeline.publication.reproduction import PACKET, reproduce, verify_packet
from tests.support import read_csv_rows, read_json, sha256_file


class ReleasePacketTests(unittest.TestCase):
    def test_hash_locked_packet_and_key_rows(self):
        result = verify_packet()
        manifest = read_json(PACKET / "manifest.json", encoding = "utf-8-sig")
        expected_files = len(manifest["files"])

        self.assertEqual(result["status"], "PASS", result["errors"])
        # Keep an independent check on the selected archived-results packet.
        self.assertEqual(expected_files, 402)
        loso_paths = {
            "feature_predictor/tables/interpretability/loso_model_coefficients.csv",
            "feature_predictor/manifests/interpretability/loso_model_provenance.json",
            "feature_predictor/tables/interpretability/loso_arcade_exclusion_diagnostic.csv",
            "feature_predictor/tables/interpretability/supplementary_table_s27.tex",
            "feature_predictor/manifests/interpretability/loso_association_provenance.json",
            "feature_predictor/tables/interpretability/loso_correlation_matrices.csv",
            "feature_predictor/tables/interpretability/loso_partial_correlations.csv",
            "feature_predictor/tables/interpretability/loso_vif.csv",
            "feature_predictor/tables/interpretability/loso_within_context_correlations.csv",
            "feature_predictor/tables/interpretability/loso_within_context_summary.csv",
            "feature_predictor/tables/interpretability/loso_coefficient_summary.csv",
        }
        packet_paths = {row["path"] for row in manifest["files"]}

        self.assertTrue(loso_paths.issubset(packet_paths))
        self.assertNotIn("feature_predictor/tables/interpretability/loso_coefficient_diagnostics.md", packet_paths)
        self.assertFalse(any(path.startswith("feature_predictor/tables/interpretability/") and path.endswith(".py") for path in packet_paths))
        self.assertTrue((repository_cli.ROOT / "src/research_pipeline/publication/loso_interpretability_coefficients.py").is_file())
        self.assertTrue((repository_cli.ROOT / "src/research_pipeline/publication/loso_interpretability_associations.py").is_file())
        self.assertNotIn("diagnostics/tables/loso_interpretability/loso_signed_normalized_coefficients.png", packet_paths)

        self.assertEqual(sum(path.startswith("streaming/tables/actions/") for path in packet_paths), 48)
        self.assertEqual(sum(path.startswith("feature_predictor/models/loso/") and path.endswith(".json") for path in packet_paths), 12)
        self.assertEqual(sum(path.startswith("feature_predictor/models/six_to_six/") and path.endswith(".json") for path in packet_paths), 1)
        self.assertEqual(sum(path.startswith("feature_predictor/tables/label_sources/") and path.endswith(".csv") for path in packet_paths), 17)

        self.assertEqual(result["files_expected"], expected_files)
        self.assertEqual(result["files_hash_validated"], expected_files + len(manifest.get("configuration_files", [])))
        self.assertEqual(result["expected_table_rows_checked"], 14)
        self.assertEqual(result["errors"], [])

    def test_figure_source_images_are_not_part_of_the_results_packet(self):
        packet_paths = {
            record["path"]
            for record in read_json(PACKET / "manifest.json")["files"]
        }

        self.assertFalse(any(path.startswith("streaming/figures/") for path in packet_paths))
        self.assertNotIn("streaming/manifests/figure2_input_manifest.json", packet_paths)
        self.assertFalse((PACKET / "streaming/figures").exists())
        self.assertFalse((PACKET / "streaming/manifests/figure2_input_manifest.json").exists())

    def test_final_campaign_metadata_distinguishes_primary_training_and_published_cohorts(self):
        summary = read_json(PACKET / "streaming/tables/publication_summary.json")
        analysis = read_json(PACKET / "streaming/manifests/analysis_manifest.json")
        training_path = PACKET / "feature_predictor/tables/training_labels_twelve_scene.csv"
        _, training_rows = read_csv_rows(training_path)

        self.assertEqual(summary["cohort"]["scenes"], 12)
        self.assertEqual(summary["cohort"]["trajectories"], 24)
        self.assertEqual(summary["cohort"]["trajectory_frame_states"], 384)
        self.assertEqual(analysis["scene_count"], 12)
        self.assertEqual(analysis["trajectory_count"], 24)
        self.assertEqual(analysis["trajectory_frame_states"], 384)
        self.assertEqual(len({row["sequence_id"] for row in training_rows}), 23)
        self.assertNotIn("dynamic_occlusion_lateral_pan_prepared_only", {row["sequence_id"] for row in training_rows})

    def test_distributed_predictor_labels_keep_source_identity_without_private_paths(self):
        packet_manifest = read_json(PACKET / "manifest.json")
        records = {row["path"]: row for row in packet_manifest["files"]}
        final_rel = "feature_predictor/tables/training_labels_twelve_scene.csv"
        base_rel = "feature_predictor/tables/training_labels_original_512spp.csv"
        final_record, base_record = records[final_rel], records[base_rel]

        for relative, record in ((final_rel, final_record), (base_rel, base_record)):
            path = PACKET / relative
            data = path.read_bytes()
            self.assertEqual(sha256_file(path), record["sha256"])
            self.assertEqual(len(data), record["bytes"])
            self.assertRegex(record["source_sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(record["source_bytes"], 0)
            self.assertNotIn(b"d:\\nesearch", data.lower())

        final_manifest = read_json(PACKET / "feature_predictor/tables/training_labels_twelve_scene.manifest.json")
        base_manifest = read_json(PACKET / "feature_predictor/tables/training_labels_original_512spp.manifest.json")
        self.assertEqual(final_manifest["labels_csv_sha256"], final_record["sha256"])
        self.assertEqual(base_manifest["training_labels_sha256"], final_manifest["original_labels_csv_sha256"])

        _, final_rows = read_csv_rows(PACKET / final_rel)
        _, base_rows = read_csv_rows(PACKET / base_rel)
        self.assertEqual(len(final_rows), 21960)
        self.assertEqual(len(base_rows), 5400)

        source_ids = {row["new_label_source_csv"] for row in final_rows}
        self.assertEqual(len(source_ids), 23)

        for row in final_rows:
            source_id = row["new_label_source_csv"]
            source_hash = row["new_label_source_sha256"]
            if source_id.startswith("source-sha256:"):
                self.assertEqual(source_id.removeprefix("source-sha256:"), source_hash)
            else:
                relative = PurePosixPath(source_id)
                self.assertFalse(relative.is_absolute(), source_id)
                self.assertNotIn("..", relative.parts, source_id)
                self.assertNotIn("\\", source_id, source_id)

                source_path = repository_cli.ROOT.joinpath(*relative.parts)
                self.assertTrue(source_path.is_file(), source_id)
                self.assertEqual(sha256_file(source_path), source_hash, source_id)

        manifest_paths = {
            "results/feature_predictor/tables/training_labels_twelve_scene.manifest.json",
            "results/feature_predictor/tables/training_labels_original_512spp.manifest.json",
        }
        model_paths = [
            row["path"] for row in packet_manifest["files"]
            if row["path"].startswith("feature_predictor/models/") and row["path"].endswith(".json")
        ]

        self.assertEqual(len(model_paths), 19)
        for relative in model_paths:
            model_path = PACKET / relative
            model = read_json(model_path)
            for key in ("training_labels_manifest", "label_manifest"):
                reference = model.get(key)
                if reference:
                    self.assertIn(reference, manifest_paths, relative)
                    self.assertTrue((repository_cli.ROOT / reference).is_file(), relative)

    def test_results_manifest_paths_are_portable_and_current(self):
        manifest = read_json(PACKET / "manifest.json")
        records = {row["path"]: row for row in manifest["files"]}
        self.assertEqual(len(records), 402)
        for relative in records:
            path = PurePosixPath(relative)
            self.assertFalse(path.is_absolute(), relative)
            self.assertNotIn("..", path.parts, relative)
            self.assertNotIn("\\", relative, relative)
            self.assertEqual(path.as_posix(), relative, relative)
            self.assertGreater(len(path.parts), 1, relative)
            self.assertIn(path.parts[1], {"tables", "manifests", "models", "figures"}, relative)
            self.assertTrue(PACKET.joinpath(*path.parts).is_file(), relative)

        self.assertTrue((PACKET / "manifest.json").is_file())
        self.assertFalse((PACKET / "path_portability_manifest.json").exists())
        self.assertNotIn("D:\\nesearch", json.dumps(manifest))

    def test_cpu_reproduction_exports_hash_checked_tables(self):
        with tempfile.TemporaryDirectory() as temp:
            output_root = Path(temp)
            output = output_root / "out"
            packet_manifest = read_json(PACKET / "manifest.json")
            for record in packet_manifest.get("configuration_files", []):
                source = repository_cli.ROOT / record["path"]
                destination = output_root / record["path"]
                destination.parent.mkdir(parents = True, exist_ok = True)
                shutil.copy2(source, destination)

            with patch("src.research_pipeline.publication.reproduction.ROOT", output_root):
                result = reproduce(output, build_figures = False)

            self.assertEqual(result["validation"]["status"], "PASS")
            expected_tables = {
                row["path"] for row in packet_manifest["files"]
                if Path(row["path"]).suffix.lower() == ".csv"
            }

            self.assertEqual(result["tables_exported"], len(expected_tables))
            self.assertEqual(len(result["table_exports"]), result["tables_exported"])
            self.assertSetEqual({table["source_path"] for table in result["table_exports"]}, expected_tables)

            # Compare both files with the recorded checksum, not just with each other.
            for table in result["table_exports"]:
                exported = output / table["path"]
                source = PACKET / table["source_path"]

                self.assertTrue(exported.is_file(), table["path"])
                self.assertEqual(sha256_file(exported), table["sha256"], table["path"])
                self.assertEqual(sha256_file(source), table["sha256"], table["source_path"])

    def test_library_modules_can_be_imported(self):
        source_root = repository_cli.ROOT / "src"
        package_root = source_root / "research_pipeline"
        for source in package_root.rglob("*.py"):
            # Mogwai/Falcor injects globals into this script at runtime.
            if source.relative_to(package_root).as_posix() == "data/falcor_capture.py":
                continue

            relative = source.relative_to(source_root).with_suffix("").as_posix().replace("/", ".")
            module_name = "src." + relative
            with self.subTest(module = module_name):
                importlib.import_module(module_name)

    def test_public_source_has_no_word_generation_dependency_or_module(self):
        root = repository_cli.ROOT
        source_files = list((root / "src").rglob("*.py")) + list((root / "tests").rglob("*.py"))
        docx_import = re.compile(r"(?m)^\s*(?:from\s+docx\b|import\s+docx\b)")
        offenders = [
            str(path.relative_to(root))
            for path in source_files
            if docx_import.search(path.read_text(encoding = "utf-8", errors = "replace"))
        ]

        self.assertEqual(offenders, [])
        for requirements in (
            root / "requirements.txt",
            root / "requirements-test.txt",
            root / "requirements-test.lock.txt",
            root / "pyproject.toml",
        ):
            self.assertNotIn("python-docx", requirements.read_text(encoding = "utf-8").lower(), str(requirements))

        self.assertFalse(any(root.rglob("*.docx")))

    def test_publication_inventory_lists_release_files_safely(self):
        root = repository_cli.ROOT
        inventory = root / "docs/FILE_INVENTORY.csv"

        self.assertTrue(inventory.is_file())
        fields, rows = read_csv_rows(inventory)
        self.assertEqual(fields, ["path", "category"])

        paths = [row["path"] for row in rows]
        self.assertEqual(len(paths), len(set(paths)))
        listed_paths = set(paths)

        for row in rows:
            raw_path = row["path"]
            posix_path = PurePosixPath(raw_path)
            windows_path = PureWindowsPath(raw_path)
            self.assertTrue(row["category"].strip(), raw_path)
            self.assertFalse(posix_path.is_absolute(), raw_path)
            self.assertFalse(windows_path.is_absolute(), raw_path)
            self.assertNotIn("\\", raw_path, raw_path)
            self.assertNotIn("..", posix_path.parts, raw_path)
            self.assertEqual(posix_path.as_posix(), raw_path, raw_path)

            path = root.joinpath(*posix_path.parts)
            self.assertTrue(path.is_file(), raw_path)
            self.assertTrue(path.resolve().is_relative_to(root.resolve()), raw_path)

        git = shutil.which("git")
        if git is None:
            self.fail("git is required to enumerate the public checkout")
        candidates = subprocess.run(
            [
                git, "-c", f"safe.directory={root}", "ls-files", "--cached", "--others",
                "--exclude-standard", "-z"
            ],
            cwd = root,
            capture_output = True,
            check = False,
        )

        self.assertEqual(candidates.returncode, 0, candidates.stderr.decode("utf-8", errors = "replace"))
        release_paths = {
            raw.decode("utf-8", errors = "strict")
            for raw in candidates.stdout.split(b"\0")
            if raw and (root / raw.decode("utf-8", errors = "strict")).is_file()
        }
        self.assertSetEqual(listed_paths, release_paths)

    def test_git_attributes_preserve_hash_locked_payload_bytes(self):
        git = shutil.which("git")
        if git is None:
            self.skipTest("git is required to evaluate the repository's .gitattributes rules")

        root = repository_cli.ROOT
        git_command = [git, "-c", f"safe.directory={root}"]
        checkout = subprocess.run(
            [*git_command, "rev-parse", "--show-toplevel"],
            env = {**os.environ, "LC_ALL": "C"},
            capture_output = True,
            text = True,
            cwd = root,
        )

        if checkout.returncode != 0:
            if "not a git repository" in checkout.stderr.lower():
                self.skipTest("Git checkout required to evaluate effective attributes")

            self.fail(checkout.stderr.strip() or "Unable to identify the Git checkout")

        if Path(checkout.stdout.strip()).resolve() != root.resolve():
            self.skipTest("The project is not the root of a Git checkout")

        packet_manifest = read_json(root / "results/manifest.json", encoding = "utf-8-sig")
        packet_paths = {
            "results/" + row["path"]
            for row in packet_manifest["files"]
        }

        protected_paths = packet_paths
        all_scene_paths = {
            path.relative_to(root).as_posix()
            for path in (root / "datasets/scenes").rglob("*.pyscene")
        }

        self.assertEqual(len(all_scene_paths), 12)
        protected_paths.update({
            "datasets/scenes/assets/moving_occlusion.usda",
            "datasets/scenes/assets/procedural_environment.hdr",
        })
        current_text_paths = {
            "README.md",
            "src/research_pipeline/cli.py",
            "configs/benchmark/runner.yaml",
            "datasets/protocols/generation_jobs.yaml"
        } | all_scene_paths

        # Query Git's effective attributes rather than matching the .gitattributes text.
        attributes = {}
        paths = sorted(protected_paths | current_text_paths)
        for start in range(0, len(paths), 48):
            result = subprocess.run(
                [*git_command, "check-attr", "text", "eol", "--", *paths[start:start + 48]],
                capture_output = True,
                text = True,
                cwd = root,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for line in result.stdout.splitlines():
                path, attribute, value = line.rsplit(": ", 2)
                attributes[(path, attribute)] = value

        for path in protected_paths:
            self.assertEqual(attributes[(path, "text")], "unset", path)

        for path in current_text_paths:
            self.assertEqual(attributes[(path, "text")], "set", path)
            self.assertEqual(attributes[(path, "eol")], "lf", path)


if __name__ == "__main__":
    unittest.main()
