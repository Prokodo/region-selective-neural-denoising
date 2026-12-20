import ast
import hashlib
import json
from pathlib import Path
import yaml


AST_VALIDATION_METHOD = "python_ast_canonical_sha256_v1"
SCENE_REGISTRY = Path(__file__).resolve().parents[3] / "datasets/protocols/scene_registry.yaml"

# These identities and historical byte hashes are the trust anchor for the
# narrowly permitted AST compatibility path.  They are intentionally limited
# to the three original confirmatory scene definitions.
_HISTORICAL_SCENES = {
    "original_geometry.dynamic_occlusion": {
        "path": "datasets/scenes/dynamic_occlusion_original.pyscene",
        "scene_id": "DynamicOcclusion",
    },
    "original_geometry.glossy_materials": {
        "path": "datasets/scenes/glossy_materials_original.pyscene",
        "scene_id": "GlossyMaterials",
    },
    "original_geometry.hf_geometry": {
        "path": "datasets/scenes/hf_geometry_original.pyscene",
        "scene_id": "HFGeometry",
    },
}
_DATASET_SCENE_IDS = {
    "original_geometry.dynamic_occlusion": "DynamicOcclusion",
    "original_geometry.glossy_materials": "GlossyMaterials",
    "original_geometry.hf_geometry": "HFGeometry",
}


def canonical_ast_sha256(source: str | bytes) -> str:
    """Hash Python syntax after stable AST-field canonicalization.

    Decode UTF-8 with an optional BOM and parse in ``exec`` mode without type
    comments. Serialize node types, every ``_fields`` entry, and typed literals
    as compact UTF-8 JSON with ``ensure_ascii=False``. Source locations are
    excluded before SHA-256 hashing.
    """

    if isinstance(source, bytes):
        source = source.decode("utf-8-sig")

    tree = ast.parse(source, filename="<scene>", mode="exec", type_comments=False)
    return canonical_ast_sha256_tree(tree)


def canonical_ast_sha256_tree(tree: ast.AST) -> str:
    payload = json.dumps(_canonical_ast_value(tree), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def historicalized_ast_sha256(source: str | bytes, scene_identity: str) -> str:
    """Normalize only the registered HDR path component before hashing.

    DynamicOcclusion and GlossyMaterials authorize one path-literal change.
    HFGeometry has no HDR rewrite and must retain its original AST.
    """

    if scene_identity not in _HISTORICAL_SCENES:
        raise ValueError(f"Unknown historical scene identity: {scene_identity}")

    if isinstance(source, bytes):
        source = source.decode("utf-8-sig")

    tree = ast.parse(source, filename="<scene>", mode="exec", type_comments=False)
    if scene_identity in {
        "original_geometry.dynamic_occlusion",
        "original_geometry.glossy_materials",
    }:
        assignments = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "environment_path"
                for target in node.targets
            )
        ]

        if len(assignments) != 1:
            raise ValueError(f"Expected one environment_path assignment in {scene_identity}")

        class _RestoreHistoricalAssetDirectory(ast.NodeTransformer):
            replaced = 0

            def visit_Constant(self, node: ast.Constant) -> ast.AST:
                if node.value == "assets":
                    self.replaced += 1
                    return ast.copy_location(ast.Constant(value="final_extension"), node)

                return node


        rewrite = _RestoreHistoricalAssetDirectory()
        assignments[0].value = rewrite.visit(assignments[0].value)

        if rewrite.replaced != 1:
            raise ValueError(f"Expected exactly one authorized HDR directory component in {scene_identity}")

    return canonical_ast_sha256_tree(tree)


def historical_scene_identities() -> frozenset[str]:
    return frozenset(_HISTORICAL_SCENES)


def identity_for_scene_name(name: str) -> str | None:
    matches = [
        identity
        for identity, spec in _HISTORICAL_SCENES.items()
        if Path(spec["path"]).name == Path(name).name
    ]

    if len(matches) > 1:
        raise ValueError(f"Ambiguous historical scene filename: {name}")

    return matches[0] if matches else None


def classify_historical_scene_source(
    path: Path,
    scene_identity: str,
    *,
    historical_sha256: str,
    historical_ast_sha256: str,
    ast_sha256: str,
) -> dict:
    """Classify a registered historical scene source.

    Historical identity, hash, size, and AST must match the registry. Changed
    bytes are accepted only when current and normalized ASTs match their baselines.
    """

    if scene_identity not in _HISTORICAL_SCENES:
        raise ValueError(f"Unknown historical scene identity: {scene_identity}")

    spec = _read_scene_registry_record(scene_identity)

    if historical_sha256 != spec["historical_source_sha256"]:
        raise ValueError(f"Incorrect historical SHA-256 for {scene_identity}")

    if historical_ast_sha256 != spec["historical_source_ast_sha256"]:
        raise ValueError(f"Incorrect historical AST baseline for {scene_identity}")

    if (
        not isinstance(ast_sha256, str)
        or len(ast_sha256) != 64
        or any(char not in "0123456789abcdef" for char in ast_sha256)
    ):
        raise ValueError(f"Invalid AST SHA-256 baseline for {scene_identity}")

    if not path.is_file():
        raise FileNotFoundError(f"Historical scene source is missing: {path}")

    raw = path.read_bytes()
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    actual_ast_sha256 = canonical_ast_sha256(raw)
    exact_bytes = actual_sha256 == historical_sha256

    if exact_bytes:
        if (
            len(raw) != spec["historical_source_size_bytes"]
            or actual_ast_sha256 != historical_ast_sha256
        ):
            raise ValueError(f"Historical source and historical AST baseline disagree for {scene_identity}")

        status = "BYTE_IDENTICAL_HISTORICAL_SOURCE"
    elif actual_ast_sha256 == ast_sha256:
        if historicalized_ast_sha256(raw, scene_identity) != historical_ast_sha256:
            raise ValueError(f"Current AST differs beyond the authorized path change for {scene_identity}")

        status = "AST_EQUIVALENT_SOURCE_BYTES_CHANGED"
    else:
        raise ValueError(f"Historical scene source is incompatible with its AST baseline: {scene_identity}")

    return {
        "scene_identity": scene_identity,
        "status": status,
        "validation_method": "sha256" if exact_bytes else AST_VALIDATION_METHOD,
        "historical_sha256": historical_sha256,
        "historical_size_bytes": spec["historical_source_size_bytes"],
        "historical_ast_sha256": historical_ast_sha256,
        "current_sha256": actual_sha256,
        "current_size_bytes": len(raw),
        "current_ast_sha256": actual_ast_sha256,
        "exact_byte_reproduction": exact_bytes,
        "render_equivalence_proven": False,
    }


def verify_confirmatory_scene(path: Path, row: dict, *, root: Path) -> dict:
    scene_identity = row.get("historical_source_id", row.get("scene_identity"))

    if not isinstance(scene_identity, str):
        raise ValueError("Scene registry row is missing its historical source identity")

    spec = _HISTORICAL_SCENES.get(scene_identity)

    if spec is None:
        raise ValueError(f"Unknown historical scene identity: {scene_identity}")

    registered = _read_scene_registry_record(scene_identity)
    expected_path = (root / registered["path"]).resolve()
    if path.resolve() != expected_path:
        raise ValueError(f"Registered scene identity/path mismatch for {scene_identity}")

    for key in (
        "historical_source_id",
        "scene_id",
        "path",
        "historical_source_sha256",
        "historical_source_ast_sha256",
        "current_ast_sha256",
    ):
        if row.get(key) != registered[key]:
            raise ValueError(f"Scene metadata differs from the registered scene catalog: {scene_identity} ({key})")

    result = classify_historical_scene_source(
        path, scene_identity,
        historical_sha256=row["historical_source_sha256"],
        historical_ast_sha256=row["historical_source_ast_sha256"],
        ast_sha256=row["current_ast_sha256"],
    )

    if result["current_ast_sha256"] != row["current_ast_sha256"]:
        raise ValueError(f"Current distributed AST differs from its registry baseline: {scene_identity}")

    return result


def verify_registered_historical_scene(
    path: Path,
    scene_identity: str,
    *,
    historical_sha256: str,
    dataset_scene_id: str,
    registry_path: Path = SCENE_REGISTRY,
) -> dict:
    if scene_identity not in _DATASET_SCENE_IDS or dataset_scene_id != _DATASET_SCENE_IDS[scene_identity]:
        raise ValueError(f"Historical scene identity mismatch: {scene_identity} != {dataset_scene_id}")

    row = _read_scene_registry_record(scene_identity, registry_path)
    return classify_historical_scene_source(
        path,
        scene_identity,
        historical_sha256=historical_sha256,
        historical_ast_sha256=row["historical_source_ast_sha256"],
        ast_sha256=row["current_ast_sha256"],
    )


def _canonical_ast_value(value: object) -> object:
    """Encode AST nodes and literals without parser location metadata."""

    if isinstance(value, ast.AST):
        return [
            "node",
            type(value).__name__,
            [
                [field, _canonical_ast_value(getattr(value, field))]
                for field in value._fields
            ],
        ]

    if isinstance(value, list):
        return ["list", [_canonical_ast_value(item) for item in value]]

    if isinstance(value, tuple):
        return ["tuple", [_canonical_ast_value(item) for item in value]]

    if value is None:
        return ["none"]

    if type(value) is bool:
        return ["bool", value]

    if type(value) is int:
        return ["int", str(value)]

    if type(value) is float:
        return ["float", value.hex()]

    if type(value) is complex:
        return ["complex", value.real.hex(), value.imag.hex()]

    if type(value) is str:
        return ["str", value]

    if type(value) is bytes:
        return ["bytes", value.hex()]

    if value is Ellipsis:
        return ["ellipsis"]

    raise TypeError(f"Unsupported Python AST literal value: {type(value).__name__}")


def _read_scene_registry_record(scene_identity: str, registry_path: Path = SCENE_REGISTRY) -> dict:
    if scene_identity not in _HISTORICAL_SCENES:
        raise ValueError(f"Unknown historical scene identity: {scene_identity}")

    document = yaml.safe_load(registry_path.read_text(encoding="utf-8-sig"))
    matches = [
        row
        for row in document.get("existing_scenes", [])
        if row.get("scene_id") == _HISTORICAL_SCENES[scene_identity]["scene_id"]
    ]

    if len(matches) != 1:
        raise ValueError(f"Expected one scene catalog row for {scene_identity}; found {len(matches)}")

    scene = matches[0]

    if scene.get("historical_source_id") != scene_identity:
        raise ValueError(f"Scene catalog has the wrong historical identity for {scene_identity}")

    row = {
        "historical_source_id": scene_identity,
        "scene_id": scene["scene_id"],
        "path": scene["path"],
        "historical_source_size_bytes": scene["historical_source_size_bytes"],
        "historical_source_sha256": scene["historical_source_sha256"],
        "historical_source_ast_sha256": scene["historical_source_ast_sha256"],
        "current_ast_sha256": scene["current_ast_sha256"],
        "validation_method": scene["validation_method"],
    }

    if row.get("validation_method") != AST_VALIDATION_METHOD:
        raise ValueError(f"Historical scene {scene_identity} has an unsupported validation method")

    for key in ("historical_source_sha256", "historical_source_ast_sha256", "current_ast_sha256"):
        digest = row.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"Historical scene {scene_identity} has an invalid {key}")

    return row
