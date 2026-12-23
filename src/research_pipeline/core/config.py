from pathlib import Path
from typing import Any

import yaml


def read_yaml_mapping(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")

    return value
