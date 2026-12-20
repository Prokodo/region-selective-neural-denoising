import hashlib

from .io import stable_json, utc_now as _shared_utc_now


def utc_now() -> str:
    return _shared_utc_now()


def _fingerprint(payload: dict) -> str:
    return hashlib.sha256(stable_json(payload)).hexdigest()
