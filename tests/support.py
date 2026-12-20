import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast


REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_files(paths: Iterable[Path]) -> dict[Path, str]:
    return {path: sha256_file(path) for path in paths}


def parse_json(text: str) -> Any:
    return json.loads(text)


def read_json(path: Path, *, encoding: str = "utf-8") -> Any:
    return parse_json(path.read_text(encoding = encoding))


def write_json(path: Path, value: Any, *, encoding: str = "utf-8", trailing_newline: bool = False, **dump_options: Any) -> None:
    text = json.dumps(value, **dump_options)
    if trailing_newline:
        text += "\n"

    path.write_text(text, encoding = encoding)


def read_csv_rows(
    path: Path,
    *,
    encoding: str = "utf-8-sig",
) -> tuple[list[str], list[dict[str, Any]]]:
    with path.open("r", encoding = encoding, newline = "") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
        return cast(list[str], fieldnames), cast(list[dict[str, Any]], rows)
