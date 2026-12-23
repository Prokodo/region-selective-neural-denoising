from pathlib import Path

from .io import atomic_write_json, sha256_file
from .provenance import utc_now


def _write_state(state_path: Path, state: dict) -> None:
    state["updated_utc"] = utc_now()
    atomic_write_json(state_path, state)


def _valid_attempt(attempt: dict, fingerprint: str | None = None) -> bool:
    if (
        fingerprint is not None and attempt.get("fingerprint") != fingerprint
    ) or attempt.get("integrity_status") != "COMPLETE":
        return False

    for path_text, expected in attempt.get("artifact_sha256", {}).items():
        path = Path(path_text)
        if not path.is_file() or sha256_file(path) != expected:
            return False

    record_path = Path(attempt.get("record_path", ""))
    return record_path.is_file() and sha256_file(record_path) == attempt.get("record_sha256")


def _phase(state: dict, name: str, status: str, detail: str, **more) -> None:
    state.setdefault("phases", {})[name] = {
        "status": status,
        "detail": detail,
        "updated_utc": utc_now(),
        **more,
    }


phase = _phase
valid_attempt = _valid_attempt
write_state = _write_state
