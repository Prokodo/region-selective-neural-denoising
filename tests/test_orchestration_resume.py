import os
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from src.research_pipeline.publication import orchestration as publication_orchestration
from src.research_pipeline import cli as repository_cli
from src.research_pipeline.experiments.scene_expansion_12 import runner as scene_expansion_12_runner
from tests.support import read_json, sha256_files


@contextmanager
def isolated_campaign_root():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for directory in ("configs", "datasets", "src"):
            shutil.copytree(
                repository_cli.ROOT / directory,
                root / directory,
                ignore = shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

        for name in ("research.py", "pyproject.toml"):
            shutil.copy2(repository_cli.ROOT / name, root / name)

        for path in repository_cli.ROOT.glob("requirements*.txt"):
            shutil.copy2(path, root / path.name)

        config_path = root / repository_cli.DEFAULT_CONFIG.relative_to(repository_cli.ROOT)
        with (
            patch.object(publication_orchestration, "ROOT", root),
            patch.object(publication_orchestration, "RUNS_ROOT", root / "runs" / "publication"),
            patch.object(scene_expansion_12_runner, "ROOT", root),
        ):
            yield root, config_path


class OrchestrationResumeTests(unittest.TestCase):
    def test_isolated_campaign_config_redirects_declared_outputs_only(self):
        with isolated_campaign_root() as (root, config_path):
            source_paths = publication_orchestration._input_paths(config_path)
            before = sha256_files(source_paths.values())
            run_root = root / "run_isolated"
            run_root.mkdir()

            copied = publication_orchestration.make_run_configuration(config_path, run_root)
            runner = publication_orchestration._load_yaml(copied["runner"])
            generation = publication_orchestration._load_yaml(copied["generation_jobs"])
            dataset = publication_orchestration._load_yaml(copied["dataset_config"])
            labels = publication_orchestration._load_yaml(copied["predictor_label_protocol"])
            analysis = publication_orchestration._load_yaml(copied["analysis_manifest"])
            run_rel = run_root.resolve().relative_to(root.resolve()).as_posix()

            self.assertEqual(runner["output_root"], run_rel)
            self.assertEqual(dataset["experiment"]["output_root"], f"{run_rel}/capture")
            self.assertTrue(all(job["output_root_override"].startswith(f"{run_rel}/capture/") for job in generation["jobs"]))

            self.assertEqual(labels["artifact_namespace"], run_root.name)
            self.assertTrue(labels["outputs"]["jobs"].startswith(f"{run_rel}/runner/predictor_labels/jobs_"))
            self.assertTrue(labels["outputs"]["units"].startswith(f"{run_rel}/runner/predictor_labels/units_"))
            self.assertEqual(analysis["output_root"], run_rel)
            self.assertEqual(analysis["runner_config"], run_rel + "/config/runner.yaml")

            # Creating a run must not modify the source configurations.
            after = sha256_files(source_paths.values())
            self.assertEqual(before, after)

    def test_full_campaign_orchestration_and_resume_are_cpu_simulated(self):
        calls = []
        with isolated_campaign_root() as (root, config_path):
            base = root / "runs" / "publication"
            run_id = "cpu_simulated_campaign"

            def fake_executor(step, env):
                calls.append(step["id"])
                result: dict[str, int | str | dict[str, int | str]] = {
                    "returncode": 0,
                    "stdout": "simulated",
                    "stderr": "",
                }

                if step.get("kind") == "timing-order":
                    result["result"] = {
                        "status": "TIMING_ORDER_PREPARED_UNTESTED",
                        "plan_path": str(base / run_id / "timing" / f"{step['mode']}.json"),
                        "process_units": 1,
                    }
                return result

            first = publication_orchestration.execute_campaign(
                config_path, run_id, executor = fake_executor,
                dependency_checker = lambda _config: [],
            )

            self.assertEqual(first["status"], "SIMULATION_COMPLETE")
            self.assertFalse(first["gpu_work_started"])
            self.assertFalse(first["frozen_publication_outputs_modified"])

            state_path = base / run_id / "manifests/campaign_state.json"
            state = read_json(state_path)
            planned = publication_orchestration._build_steps(
                publication_orchestration.publication_plan(config_path),
                Path(state["run_config"]), base / run_id,
            )

            gpu_steps = [step["id"] for step in planned if publication_orchestration._is_gpu_step(step)]
            first_call_count = len(calls)
            self.assertCountEqual(calls, [step["id"] for step in planned])

            # Resume skips completed CPU stages and retries simulated GPU stages.
            second = publication_orchestration.execute_campaign(
                config_path, run_id, resume = True, executor = fake_executor,
                dependency_checker = lambda _config: [],
            )
            self.assertEqual(second["status"], "SIMULATION_COMPLETE")
            self.assertFalse(second["gpu_work_started"])
            self.assertEqual(calls[first_call_count:], gpu_steps)

            state = read_json(state_path)
            self.assertNotIn("gpu_stages_started", state)
            self.assertTrue(state["simulated_gpu_steps_scheduled"])

    def test_resume_fingerprint_includes_protocol_and_native_source_dependencies(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "configs").mkdir()
            (root / "datasets").mkdir()
            (root / "src" / "native").mkdir(parents = True)

            (root / "requirements-test.lock.txt").write_text("locked==1\n", encoding = "utf-8")
            (root / "research.py").write_text("# entry point\n", encoding = "utf-8")
            (root / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding = "utf-8")

            config = root / "configs" / "publication.yaml"
            config.write_text(
                "existing_runtime_config: configs/runtime.yaml\n"
                "analysis_manifest: configs/analysis.yaml\n",
                encoding = "utf-8",
            )
            (root / "configs" / "runtime.yaml").write_text(
                "oidn:\n  binary_dir: missing\n",
                encoding = "utf-8",
            )

            # The trajectory manifest is referenced indirectly through the analysis manifest.
            protocol = root / "configs" / "analysis.yaml"
            protocol.write_text("trajectory_manifest: datasets/trajectory_manifest.yaml\n", encoding = "utf-8")
            trajectory = root / "datasets" / "trajectory_manifest.yaml"
            trajectory.write_text("frames: 16\n", encoding = "utf-8")
            native = root / "src" / "native" / "worker.cpp"
            native.write_text("int worker() { return 1; }\n", encoding = "utf-8")

            with (
                patch.object(publication_orchestration, "ROOT", root),
                patch.dict(os.environ, {}, clear = True),
            ):
                environment: dict[str, str] = {}
                first = publication_orchestration.environment_fingerprint(config, env = environment)

                # Check for repository-relative paths with POSIX separators.
                source = first["source"]
                self.assertIn(trajectory.relative_to(root).as_posix(), source)
                self.assertIn(native.relative_to(root).as_posix(), source)

                trajectory.write_text("frames: 17\n", encoding = "utf-8")
                second = publication_orchestration.environment_fingerprint(config, env = environment)
                self.assertNotEqual(first["fingerprint"], second["fingerprint"])

                native.write_text("int worker() { return 2; }\n", encoding = "utf-8")
                third = publication_orchestration.environment_fingerprint(config, env = environment)
                self.assertNotEqual(second["fingerprint"], third["fingerprint"])

    def test_failed_gpu_worker_reports_attempt_without_claiming_activity(self):
        with self.subTest(scenario = "failure before validation"):
            # A failed worker does not establish whether GPU work actually started.
            summary = publication_orchestration._gpu_activity_summary([
                {"gpu_stage": True, "status": "FAILED"},
            ])

            self.assertTrue(summary["gpu_stage_attempted"])
            self.assertIsNone(summary["gpu_work_started"])
            self.assertFalse(summary["gpu_stage_validated"])
            self.assertEqual(summary["gpu_activity_status"], "FAILED_STAGE_UNCONFIRMED")

        with self.subTest(scenario = "failure after validation"):
            summary = publication_orchestration._gpu_activity_summary([
                {"gpu_stage": True, "status": "VALIDATED"},
                {"gpu_stage": True, "status": "FAILED"},
            ])

            self.assertTrue(summary["gpu_work_started"])
            self.assertTrue(summary["gpu_stage_validated"])
            self.assertEqual(summary["gpu_activity_status"], "FAILED_STAGE_UNCONFIRMED_AFTER_VALIDATED_STAGE")

        with self.subTest(scenario = "simulated failure"):
            summary = publication_orchestration._gpu_activity_summary(
                [{"gpu_stage": True, "status": "FAILED"}], simulated = True,
            )

            self.assertTrue(summary["gpu_stage_attempted"])
            self.assertFalse(summary["gpu_work_started"])
            self.assertFalse(summary["gpu_stage_validated"])
            self.assertEqual(summary["gpu_activity_status"], "SIMULATED")

    def test_failed_simulated_gpu_dispatch_is_reported_by_campaign(self):
        with isolated_campaign_root() as (root, config_path):
            base = root / "runs" / "publication"
            def fail_first_gpu_step(step, _env):
                if publication_orchestration._is_gpu_step(step):
                    return {"returncode": 1, "stdout": "", "stderr": "simulated failure"}

                result: dict[str, int | str | dict[str, int | str]] = {
                    "returncode": 0,
                    "stdout": "simulated",
                    "stderr": "",
                }

                if step.get("kind") == "timing-order":
                    result["result"] = {
                        "status": "TIMING_ORDER_PREPARED_UNTESTED",
                        "plan_path": str(base / "failed_gpu" / "timing" / "plan.json"),
                        "process_units": 1,
                    }
                return result

            result = publication_orchestration.execute_campaign(
                config_path, "failed_gpu", executor = fail_first_gpu_step,
                dependency_checker = lambda _config: [],
            )

        self.assertEqual(result["status"], "FAILED")
        self.assertTrue(result["gpu_stage_attempted"])
        self.assertFalse(result["gpu_work_started"])
        self.assertFalse(result["gpu_stage_validated"])
        self.assertEqual(result["gpu_activity_status"], "SIMULATED")

    def test_resume_classification_does_not_treat_cpu_training_authorization_as_gpu(self):
        plan = publication_orchestration.publication_plan(repository_cli.DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as temp:
            steps = publication_orchestration._build_steps(plan, Path(temp) / "runner.yaml", Path(temp))

        by_id = {step["id"]: step for step in steps}
        # The authorization flag alone does not determine whether a stage uses the GPU.
        self.assertIn("--execute-gpu", by_id["fit-six-to-six-transfer"]["argv"])
        self.assertFalse(publication_orchestration._is_gpu_step(by_id["fit-six-to-six-transfer"]))
        self.assertTrue(publication_orchestration._is_gpu_step(by_id["quality-shared-oidn-optix"]))
        self.assertTrue(publication_orchestration._is_gpu_step(by_id["run-timing-batch-shared"]))
        self.assertTrue(publication_orchestration._is_gpu_step(by_id["round-robin-quality"]))

    def test_missing_dependencies_block_execute_without_creating_run(self):
        with isolated_campaign_root() as (root, config_path):
            base = root / "runs" / "publication"
            executor = Mock()
            result = publication_orchestration.execute_campaign(
                config_path, "blocked_cpu_preflight", executor = executor,
                dependency_checker = lambda _config: [{"dependency": "fake SDK", "reason": "not installed"}],
            )

            self.assertEqual(result["status"], "BLOCKED_BEFORE_EXECUTION")
            self.assertFalse(result["writes_performed"])
            self.assertFalse(result["gpu_work_started"])
            self.assertFalse((base / "blocked_cpu_preflight").exists())
            executor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
