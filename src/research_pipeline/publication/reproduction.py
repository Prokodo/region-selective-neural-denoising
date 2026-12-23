import csv
import importlib
import json
import os
from pathlib import Path
import shutil
from datetime import datetime
from typing import Any


from ..core.io import sha256_file

ROOT = Path(__file__).resolve().parents[3]
PACKET = ROOT / "results"
from .paths import resolve_packet_path



def _rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def verify_packet() -> dict[str, Any]:
    """Verify release-packet paths, sizes, hashes, cohort identity, and table counts.

    Packet paths are resolved beneath the packaged results root, while configuration
    records are restricted to repository ``configs``. Every mismatch is accumulated
    so a single run reports the full set of release-integrity failures.
    """
    manifest_path = PACKET / "manifest.json"

    if not manifest_path.is_file():
        return {"status": "BLOCKED", "errors": [f"Missing compact reproduction manifest: {manifest_path}"]}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    checked = 0

    for record in manifest.get("files", []):
        rel = Path(record.get("path", ""))

        if rel.is_absolute() or ".." in rel.parts:
            errors.append(f"Unsafe packet path: {record.get('path')}")
            continue

        try:
            path = resolve_packet_path(record.get("path", ""), packet_root=PACKET)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"Packet path resolution failed for {record.get('path')}: {exc}")
            continue

        if not path.is_file():
            errors.append(f"Packet file missing: {record.get('path')}")
        elif path.stat().st_size != record.get("bytes") or sha256_file(path) != record.get("sha256"):
            errors.append(f"Packet file hash/size mismatch: {record.get('path')}")
        else:
            checked += 1

    for record in manifest.get("configuration_files", []):
        relative = Path(record.get("path", ""))

        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("configs",):
            errors.append(f"Unsafe configuration path: {record.get('path')}")
            continue

        path = (ROOT / relative).resolve()

        if not path.is_relative_to(ROOT) or not path.is_file():
            errors.append(f"Configuration file missing: {record.get('path')}")
        elif path.stat().st_size != record.get("bytes") or sha256_file(path) != record.get("sha256"):
            errors.append(f"Configuration file hash/size mismatch: {record.get('path')}")
        else:
            checked += 1

    cohort = manifest.get("cohort", {})

    if (cohort.get("scenes"), cohort.get("trajectories"), cohort.get("frame_states")) != (12, 24, 384):
        errors.append(
            "Release packet does not identify the current 12-scene/24-trajectory/384-state cohort",
        )

    try:
        analysis = resolve_packet_path(
            "streaming/manifests/analysis_manifest.json",
            packet_root=PACKET,
        )
        parsed = json.loads(analysis.read_text(encoding="utf-8"))

        if (parsed.get("scene_count"), parsed.get("trajectory_count"), parsed.get("trajectory_frame_states")) != (12, 24, 384):
            errors.append("Packaged analysis manifest has the wrong current cohort")
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"Packaged current analysis manifest is missing or invalid: {exc}")

    expected_rows = {
        "oracle/tables/full_grid_matched_actions_512spp.csv": 58320,
        "oracle/tables/cross_reference_oracle_512spp.csv": 4860,
        "oracle/tables/S11_oracle_all_648_cells.csv": 648,
        "oracle/tables/S12_ab_scene_54_cells.csv": 54,
        "oracle/tables/S12_ab_equal_scene_macro_18_cells.csv": 18,
        "oracle/tables/S13_area_weighting_by_scene_27_cells.csv": 27,
        "oracle/tables/S13_area_weighting_overall_3_budgets.csv": 3,
        "round_robin/tables/round_robin_timing_results.csv": 960,
        "round_robin/tables/round_robin_timing_process_medians.csv": 240,
        "round_robin/tables/independent_session/round_robin_quality_results.csv": 96,
        "round_robin/tables/independent_session/round_robin_per_frame.csv": 384,
        "backend_timing/tables/timing_process_medians.csv": 960,
        "backend_timing/tables/timing_frame_rows.csv": 3840,
        "backend_timing/tables/execution_order.csv": 960,
    }

    for rel, expected in expected_rows.items():
        try:
            path = resolve_packet_path(rel, packet_root=PACKET)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"Required reproduction table missing or invalid: {rel}: {exc}")
            continue

        if not path.is_file():
            errors.append(f"Required reproduction table missing: {rel}")
        else:
            try:
                actual = _rows(path)

                if actual != expected:
                    errors.append(f"Row count mismatch for {rel}: expected {expected}, found {actual}")
            except (OSError, UnicodeError, csv.Error) as exc:
                errors.append(f"Could not read {rel}: {type(exc).__name__}: {exc}")
    # Validate the matched timing evidence without relying on development-run
    # status reports or private workspace manifests.
    provenance_path = PACKET / "streaming/manifests/four_method_timing_provenance.json"
    validation_path = PACKET / "streaming/manifests/four_method_timing_validation.json"
    order_path = PACKET / "backend_timing/tables/execution_order.csv"

    if all(path.is_file() for path in (provenance_path, validation_path, order_path)):
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            timing_validation = json.loads(validation_path.read_text(encoding="utf-8"))

            with order_path.open("r", encoding="utf-8-sig", newline="") as stream:
                ordered = list(csv.DictReader(stream))

            method_counts = provenance.get("unit_counts_by_configuration", {})
            expected_methods = {
                "AgeMotion_K4_H48_HIGH", "FeaturePredictor_K4_H48_HIGH",
                "FullRUN_HIGH", "RoundRobinK4"
            }

            if provenance.get("timing_unit_count") != 960 or provenance.get("validated_units") != 960:
                errors.append("Latest unified timing provenance does not record 960 validated processes")

            if set(method_counts) != expected_methods or set(method_counts.values()) != {240}:
                errors.append(
                    "Latest unified timing provenance must record 240 process units for each of four methods",
                )

            if (timing_validation.get("manifest_sha256") != provenance.get("source_manifest_sha256")
                or timing_validation.get("state_sha256") != provenance.get("source_state_sha256")):
                errors.append("Latest timing provenance hashes do not match the retained validation record")

            if timing_validation.get("status") != "VALIDATED" or (
                    timing_validation.get("process_rows"), timing_validation.get("frame_rows"),
                    timing_validation.get("scene_rows")
            ) != (960, 3840, 48):
                errors.append(
                    "Latest timing analysis validation does not record the complete validated process/frame/scene rows",
                )

            validation_methods = timing_validation.get("method_counts", {})

            if set(validation_methods.values()) != {240} or len(validation_methods) != 4:
                errors.append(
                    "Latest timing analysis validation must record 240 process rows for each of four methods",
                )

            classifications = timing_validation.get("classification_counts_by_method", {})

            if (len(classifications) != 4
                or any(counts.get("UNATTRIBUTED_GPU_CONTEXTS_PRESENT") != 240 for counts in classifications.values())):
                errors.append("Latest timing validation no longer records the shared WDDM GPU-context limitation")

            replay = provenance.get("order_replay_check", {})

            if (provenance.get("seed") != 20261126
                or provenance.get("four_method_shuffle_seed") != 20261126
                or provenance.get("four_method_shuffle_rng") != "Python random.Random"
                or replay.get("seed_20261126_exact_configuration_matches") != 960):
                errors.append("Latest timing provenance does not match the recorded four-method order")

            timing_boundary = provenance.get("timing_boundary", "").lower()

            if "pipeline_latency_ms" not in timing_boundary or "excludes" not in timing_boundary:
                errors.append("Latest timing provenance does not preserve the host-wall timing boundary")

            order_values = [int(row["recorded_order"]) for row in ordered]

            if order_values != list(range(1, 961)):
                errors.append("Latest timing execution-order CSV is not a complete ordered 1..960 record")

            if any(row.get("status") != "VALIDATED" for row in ordered):
                errors.append("Latest timing execution-order CSV contains a process not marked VALIDATED")

            start_times = [datetime.fromisoformat(row["started_utc"]) for row in ordered]

            if any(right <= left for left, right in zip(start_times, start_times[1:])):
                errors.append(
                    "Latest timing execution-order CSV is not strictly chronological by worker start time",
                )

            expected_frames = "33;34;37;39"

            if any(row.get("report_frames") != expected_frames for row in ordered):
                errors.append("Latest timing order does not consistently record reporting frames 33;34;37;39")

            blocks = [ordered[index:index + 4] for index in range(0, len(ordered), 4)]

            if len(blocks) != 240:
                errors.append("Latest timing order does not contain 240 trajectory-by-repetition blocks")

            block_keys = []

            for block_index, block in enumerate(blocks, start=1):
                keys = {(row.get("trajectory_id"), row.get("process_repetition"), row.get("scene_id"))
                        for row in block}
                methods = {row.get("configuration_id") for row in block}

                if len(keys) != 1 or methods != expected_methods:
                    errors.append(
                        f"Timing block {block_index} does not contain one matched trajectory/repetition and all four methods",
                    )
                    continue

                block_keys.append(next(iter(keys)))

            if len(set(block_keys)) != 240:
                errors.append("Latest timing order contains duplicate or missing trajectory/repetition blocks")

            if len({key[0] for key in block_keys}) != 24 or len({key[1] for key in block_keys}) != 10:
                errors.append("Latest timing order does not cover 24 trajectories and 10 process repetitions")
        except (OSError, KeyError, TypeError, ValueError, UnicodeError, csv.Error) as exc:
            errors.append(f"Latest timing campaign provenance/order check failed: {type(exc).__name__}: {exc}")
    else:
        errors.append(
            "Matched four-method timing provenance, validation, or execution-order record is missing",
        )

    rr_quality = PACKET / "round_robin/tables/independent_session/round_robin_quality_results.csv"

    if rr_quality.is_file():
        with rr_quality.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))

        rr_rows = [row for row in rows if row.get("method") == "RoundRobinK4"]

        if len(rr_rows) != 24 or len({row.get("trajectory_id") for row in rr_rows}) != 24:
            errors.append(
                "Round-Robin quality table must contain one validated row for each of 24 trajectories",
            )

    return {
        "status": "PASS" if not errors else "FAIL",
        "scope": "cpu_release_packet",
        "packet_status": manifest.get("status"),
        "files_expected": len(manifest.get("files", [])),
        "files_hash_validated": checked,
        "expected_table_rows_checked": len(expected_rows),
        "errors": errors,
        "gpu_work_started": False,
        "manuscript_accessed": False,
    }


def reproduce(output_dir: Path, build_figures: bool = True) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()

    if not output_dir.is_relative_to(ROOT):
        raise ValueError("CPU reproduction output must be inside this checkout")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty reproduction output: {output_dir}")

    validation = verify_packet()

    if validation.get("status") != "PASS":
        raise RuntimeError(f"Compact publication packet failed validation: {validation.get('errors')}")

    output_dir.mkdir(parents=True, exist_ok=True)
    packet_manifest = json.loads((PACKET / "manifest.json").read_text(encoding="utf-8"))
    table_exports: list[dict[str, Any]] = []
    table_root = output_dir / "tables"

    for record in packet_manifest.get("files", []):
        rel = Path(record.get("path", ""))

        if rel.suffix.lower() != ".csv":
            continue

        source = resolve_packet_path(rel.as_posix(), packet_root=PACKET)
        destination = table_root / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied_hash = sha256_file(destination)

        if copied_hash != record.get("sha256") or destination.stat().st_size != record.get("bytes"):
            raise RuntimeError(f"Copied table failed packet integrity check: {rel.as_posix()}")

        table_exports.append({
            "path": destination.relative_to(output_dir).as_posix(),
            "source_path": rel.as_posix(), "bytes": destination.stat().st_size,
            "sha256": copied_hash
        })

    result: dict[str, Any] = {
        "status": "CPU_PACKET_VERIFIED",
        "validation": validation,
        "output_dir": output_dir.relative_to(ROOT).as_posix(),
        "reproduction_level": "published aggregate validation; not full image/GPU reproduction",
        "packet_manifest_sha256": sha256_file(PACKET / "manifest.json"),
        "tables_exported": len(table_exports),
        "table_exports": table_exports,
        "gpu_work_started": False,
        "manuscript_written": False,
    }

    if build_figures:
        os.environ["RESEARCH_REPRO_DATA_ROOT"] = str(PACKET)
        os.environ["RESEARCH_OUTPUT_DIR"] = str(output_dir / "figures")
        from . import figures as final_publication_figures
        figures = importlib.reload(final_publication_figures).build()
        result["figures"] = figures
        result["status"] = "CPU_PACKET_VALIDATED_AND_FIGURES_REBUILT"

    path = output_dir / "reproduction_validation.json"

    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result
