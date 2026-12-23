import csv
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")


def atomic_write_json_sorted(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_write_json_sorted_newline(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def json_bytes(value: Any) -> bytes:
    """Encode canonical, human-readable UTF-8 JSON with a final newline."""
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def write_json(path: str | Path, value: Any) -> None:
    """Atomically write formatted, key-sorted UTF-8 JSON with a final newline."""
    atomic_write_bytes(Path(path), json_bytes(value))


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

        # Windows may temporarily deny replacement while another process
        # holds the destination file. Retry only the specified Windows errors.
        for attempt in range(12):
            try:
                os.replace(tmp_name, path)
                break
            except PermissionError as exc:
                if os.name != "nt" or getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 11:
                    raise

                time.sleep(min(0.05 * (2 ** attempt), 0.5))
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass


def sha256_file(path: str | Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hash_bytes(encoded)


def read_json(path: str | Path, *, encoding: str = "utf-8") -> Any:
    return json.loads(Path(path).read_text(encoding=encoding))


def read_csv_dicts(path: str | Path, *, encoding: str = "utf-8-sig") -> list[dict[str, str]]:
    with Path(path).open("r", encoding=encoding, newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv_dicts_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def write_csv_first_row_atomic(
    path: Path,
    rows: list[dict],
    *,
    extrasaction: Literal["raise", "ignore"] = "raise",
) -> None:
    """Write UTF-8 CSV using the first row's key order, or an empty file for no rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fields = list(rows[0]) if rows else []

    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction=extrasaction)

        if fields:
            writer.writeheader()
            writer.writerows(rows)

        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def stable_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def stable_json_digest(value: Any) -> str:
    return hash_bytes(stable_json(value))


def hash_tree_inputs(paths: list[Path]) -> dict[str, str]:
    return {
        str(p.resolve()): sha256_file(p)
        for p in sorted(paths, key=lambda x: str(x).casefold())
    }
