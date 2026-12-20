import csv
import io
import math
import os
from pathlib import Path
import tempfile

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..core.io import atomic_write_bytes, sha256_file, read_json as _shared_read_json


def _read_json(path: Path) -> dict:
    return _shared_read_json(path)


def _atomic_write_text(path: Path, value: str, errors: str = "strict") -> None:
    atomic_write_bytes(path, value.encode("utf-8", errors=errors))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        atomic_write_bytes(path, b"")
        _atomic_write_text(path.with_suffix(".tex"), "% No valid rows; table not generated.\n")
        return

    fields = list(dict.fromkeys(key for row in rows for key in row.keys()))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)

    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()

            for row in rows:
                writer.writerow(row)

            stream.flush()
            os.fsync(stream.fileno())

        os.replace(tmp_name, path)
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass

    label = "tab:" + "".join(character if character.isalnum() else "_" for character in path.stem)
    _write_latex_table(
        path.with_suffix('.tex'),
        rows,
        fields,
        f'Generated results from {path.name}',
        label,
    )


def _latex_escape(value: str) -> str:
    if value is None:
        return ""

    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"
    }
    return "".join(replacements.get(ch, ch) for ch in str(value))


def _write_latex_table(
    path: Path,
    rows: list[dict],
    columns: list[str],
    caption: str,
    label: str,
) -> None:
    spec = "l" * len(columns)
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{_latex_escape(caption)}}}",
        rf"\label{{{label}}}", r"\resizebox{\textwidth}{!}{%", rf"\begin{{tabular}}{{{spec}}}", r"\hline",
        " & ".join(_latex_escape(x) for x in columns) + r" \\", r"\hline"
    ]

    for row in rows:
        lines.append(" & ".join(_latex_escape(row.get(c, "")) for c in columns) + r" \\")

    lines.extend([r"\hline", r"\end{tabular}}", r"\end{table}"])
    _atomic_write_text(path, "\n".join(lines) + "\n")


def _save_figure(fig, stem: Path) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)

    for suffix, options in (
            (".pdf", {"metadata": {"Creator": "research.py"}}),
            (".svg", {"metadata": {"Date": None, "Creator": "research.py"}}),
            (".png", {"dpi": 300})
    ):
        fd, tmp_name = tempfile.mkstemp(prefix=f".{stem.name}.", suffix=".tmp", dir=stem.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)

        try:
            fig.savefig(tmp_path, format=suffix[1:], bbox_inches="tight", **options)
            os.replace(tmp_path, stem.with_suffix(suffix))
        finally:
            tmp_path.unlink(missing_ok=True)

    plt.close(fig)
    return [str(stem.with_suffix(suffix).resolve()) for suffix in (".pdf", ".svg", ".png")]


def _collect_units(exp_dir: Path) -> tuple[list[dict], list[dict], list[dict], list[dict], int]:
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not state_path.is_file():
        return [], [], [], 0

    state = _read_json(state_path)
    profiles, policies, oracle_records, halo_records, invalid_attempts = [], [], [], [], 0

    for phase_key, phase in state.get("units", {}).items():
        all_attempts = phase.get("attempts", [])
        latest_id = phase.get("latest_attempt_id")

        if latest_id is not None:
            # Older successful attempts remain in the checkpoint history, but
            # must not be pooled into current report tables after a forced rerun.
            attempts = [attempt for attempt in all_attempts if attempt.get("attempt_id") == latest_id]
            invalid_attempts += sum((attempt.get('integrity_status') in ('FAILED', 'INVALID') for attempt in all_attempts if attempt.get('attempt_id') != latest_id))
        elif all_attempts:
            # Compatibility with checkpoints written before latest_attempt_id.
            attempts = all_attempts[-1:]

        for attempt in attempts:
            if attempt.get("integrity_status") != "COMPLETE":
                if attempt.get("integrity_status") in ("FAILED", "INVALID"):
                    invalid_attempts += 1

                continue

            if any(
                (
                    not Path(path).is_file() or sha256_file(Path(path)) != digest
                    for path, digest in attempt.get('artifact_sha256', {}).items()
                )
            ):
                invalid_attempts += 1
                continue

            record_path = Path(attempt["record_path"])

            if not record_path.is_file() or sha256_file(record_path) != attempt.get("record_sha256"):
                invalid_attempts += 1
                continue

            record = _read_json(record_path)
            record["_unit_key"] = phase_key.split(":", 1)[1] if ":" in phase_key else phase_key

            if phase_key.startswith("gpu_profiling:"):
                profiles.append(record)
            elif phase_key.startswith("sequential_validation:"):
                policies.append(record)
            elif phase_key.startswith("shared_state_oracle:"):
                oracle_records.append(record)
            elif phase_key.startswith("halo_validation:"):
                halo_records.append(record)

    return profiles, policies, oracle_records, halo_records, invalid_attempts


def _collect_phase_records(exp_dir: Path, phase_name: str) -> tuple[list[dict], int]:
    """Read latest hash-valid records for a diagnostic phase."""
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not state_path.is_file():
        return [], 0

    state = _read_json(state_path)
    records, invalid = [], 0
    prefix = phase_name + ":"

    for unit_key, unit in state.get("units", {}).items():
        if not unit_key.startswith(prefix):
            continue

        attempts = unit.get("attempts", [])
        latest_id = unit.get("latest_attempt_id")
        attempt = next((row for row in attempts if row.get("attempt_id") == latest_id), None)

        if attempt is None and attempts:
            attempt = attempts[-1]

        if not attempt or attempt.get("integrity_status") != "COMPLETE":
            invalid += 1
            continue

        if any(
            (
                not Path(path).is_file() or sha256_file(Path(path)) != digest
                for path, digest in attempt.get('artifact_sha256', {}).items()
            )
        ):
            invalid += 1
            continue

        record_path = Path(attempt.get("record_path", ""))

        if not record_path.is_file() or sha256_file(record_path) != attempt.get("record_sha256"):
            invalid += 1
            continue

        record = _read_json(record_path)
        record["_unit_key"] = unit_key[len(prefix):]
        records.append(record)

    return records, invalid


def _write_csv_plain(path: Path, rows: list[dict]) -> None:
    """Write a source CSV without expanding a potentially large TeX table."""

    if not rows:
        atomic_write_bytes(path, b"")
        return

    fields = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

    atomic_write_bytes(path, buffer.getvalue().encode("utf-8"))


def _csv_float(row: dict, key: str) -> float | None:
    value = row.get(key)

    if value in (None, ""):
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    return result if math.isfinite(result) else None


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _quality_read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _quality_float(row: dict, key: str, default: float = float("nan")) -> float:
    value = row.get(key)

    if value in (None, ""):
        return default

    try:
        return float(value)
    except (TypeError, ValueError):
        return default
