import hashlib

from .io import stable_json, utc_now


def _fingerprint(payload: dict) -> str:
    return hashlib.sha256(stable_json(payload)).hexdigest()


fingerprint = _fingerprint

__all__ = ["fingerprint", "utc_now"]
