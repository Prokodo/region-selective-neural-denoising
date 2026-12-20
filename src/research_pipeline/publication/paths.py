import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from ..core.io import sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
PACKET_ROOT = ROOT / "results"


def _sha256(path: Path) -> str:
    return _hash_file(Path(path))


def _safe_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Expected a canonical repository-relative POSIX path: {value!r}")

    path = PurePosixPath(value)

    if (not path.parts or path.is_absolute() or PureWindowsPath(value).is_absolute()
        or ".." in path.parts or path.as_posix() != value):
        raise ValueError(f"Unsafe or noncanonical repository-relative path: {value!r}")

    return value


def _manifest_records(manifest_path: Path, path_field: str) -> dict[str, dict]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Distribution manifest is missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    records: dict[str, dict] = {}

    for record in manifest.get("files", []):
        relative = _safe_relative_path(record.get(path_field, ""))

        if relative in records:
            raise ValueError(f"Duplicate distribution path: {relative}")

        records[relative] = record

    return records


def _resolve_distributed_file(
    repository: Path,
    relative: str,
    record: dict,
    *,
    expected_sha256: str | None = None,
    size_field: str,
) -> Path:
    path = (repository / Path(relative)).resolve()

    if not path.is_relative_to(repository) or not path.is_file():
        raise FileNotFoundError(f"Distributed file is missing: {relative}")

    actual_sha256 = _sha256(path)

    if actual_sha256 != record.get("sha256") or path.stat().st_size != record.get(size_field):
        raise ValueError(f"Distributed file hash/size mismatch for {relative}")

    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(f"Expected SHA-256 mismatch for {relative}")

    return path


def resolve_packet_path(
    package_path: str,
    *,
    packet_root: Path | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Resolve one canonical results-relative path and verify its current bytes."""
    packet = (packet_root or PACKET_ROOT).expanduser().resolve()
    relative = _safe_relative_path(package_path)
    records = _manifest_records(packet / "manifest.json", "path")
    record = records.get(relative)

    if record is None:
        raise FileNotFoundError(f"Unknown publication package path: {package_path}")

    return _resolve_distributed_file(
        packet,
        relative,
        record,
        expected_sha256=expected_sha256,
        size_field="bytes",
    )
