import ast
import io
import json
from pathlib import Path
import tokenize
from typing import Any

from ..core.io import hash_bytes


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "datasets" / "scenes"

SOURCES = {
    "DynamicOcclusion": "datasets/scenes/dynamic_occlusion_original.pyscene",
    "GlossyMaterials": "datasets/scenes/glossy_materials_original.pyscene",
    "HFGeometry": "datasets/scenes/hf_geometry_original.pyscene",
    "IrregularAtrium": "datasets/scenes/scene_expansion_12/scene_07_irregular_atrium.pyscene",
    "ReflectiveTransitHall": "datasets/scenes/scene_expansion_12/scene_08_reflective_transit_hall.pyscene",
    "FiligreeWorkshop": "datasets/scenes/scene_expansion_12/scene_09_filigree_workshop.pyscene",
    "LayeredMesaVista": "datasets/scenes/scene_expansion_12/scene_10_layered_mesa_vista.pyscene",
    "ChiaroscuroStudio": "datasets/scenes/scene_expansion_12/scene_11_chiaroscuro_studio.pyscene",
}

OUTPUT_NAMES = {
    "DynamicOcclusion": "dynamic_occlusion",
    "GlossyMaterials": "glossy_materials",
    "HFGeometry": "hf_geometry",
    "IrregularAtrium": "irregular_atrium",
    "ReflectiveTransitHall": "reflective_transit_hall",
    "FiligreeWorkshop": "filigree_workshop",
    "LayeredMesaVista": "layered_mesa_vista",
    "ChiaroscuroStudio": "chiaroscuro_studio",
}

MOVING_GALLERY = {
    "scene": "datasets/scenes/scene_expansion_12/scene_12_moving_occlusion_gallery.pyscene",
    "usd": "datasets/scenes/scene_expansion_12/moving_occlusion.usda",
}

_LEGACY_ENVIRONMENT_PATH = ("datasets", "scenes", "final_extension", "procedural_environment.hdr")
_SHARED_ENVIRONMENT_PATH = ("datasets", "scenes", "assets", "procedural_environment.hdr")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assets").mkdir(parents=True, exist_ok=True)

    records = []

    for scene_id, rel in SOURCES.items():
        source = ROOT / rel
        raw = source.read_bytes()
        text = raw.decode("utf-8-sig")

        corrected, edits = correct(scene_id, source, text)
        destination = OUT / f"{OUTPUT_NAMES[scene_id]}.pyscene"
        payload = corrected.encode("utf-8")

        if destination.exists() and destination.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite a different variant: {destination}")

        destination.write_bytes(payload)
        records.append({
            "scene_id": scene_id,
            "version": "geometry_v2_candidate",
            "source_path": rel,
            "source_sha256": hash_bytes(raw),
            "variant_path": destination.relative_to(ROOT).as_posix(),
            "variant_sha256": hash_bytes(payload),
            "confirmed_source_error": (
                "Falcor TriangleMesh.createQuad() is an XZ plane with +Y normal; "
                "source rotated a named ground by -90 degrees around X, placing it vertically through the scene."
            ),
            "edits": edits,
            "runtime_validation": "PENDING",
            "scientific_outputs": "NONE_GENERATED_BY_THIS_SCRIPT",
        })

    records.extend(corrected_moving_gallery())
    manifest_scenes: list[dict[str, Any]] = records
    manifest: dict[str, Any] = {
        "schema": "versioned_scene_geometry_correction_manifest_v1",
        "experiment_id": "scene_geometry_correction_20261116",
        "status": "STATIC_VARIANTS_PREPARED_RUNTIME_PENDING",
        "falcor_quad_definition": (
            "TriangleMesh.createQuad() is in XZ with +Y normal; verified in "
            "vendor/Falcor/Source/Falcor/Scene/TriangleMesh.cpp."
        ),
        "scenes": manifest_scenes,
    }

    manifest_path = OUT / "scene_geometry_correction_manifest.json"
    data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    if manifest_path.exists():
        existing_data: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(existing_data, dict):
            raise ValueError(f"Existing geometry correction manifest must be an object: {manifest_path}")
        existing: dict[str, Any] = existing_data
        existing_scenes_value = existing.get("scenes", [])
        if not isinstance(existing_scenes_value, list):
            raise ValueError(f"Existing geometry correction manifest has an invalid scenes list: {manifest_path}")
        existing_scenes: list[dict[str, Any]] = [
            row for row in existing_scenes_value
            if isinstance(row, dict) and isinstance(row.get("scene_id"), str)
        ]
        known = {
            (str(row["scene_id"]), str(row.get("asset_role", "scene_definition"))): row
            for row in existing_scenes
        }

        for row in manifest_scenes:
            key = (row["scene_id"], row.get("asset_role", "scene_definition"))
            if key in known and known[key] != row:
                raise FileExistsError(f"Refusing to change already-recorded source/variant: {key}")

        merged = {
            (str(row["scene_id"]), str(row.get("asset_role", "scene_definition"))): row
            for row in existing_scenes
        }

        merged.update(
            {(row["scene_id"], row.get("asset_role", "scene_definition")): row for row in manifest_scenes},
        )
        manifest["scenes"] = [merged[key] for key in sorted(merged)]
        data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    manifest_path.write_bytes(data)


def correct(name: str, source: Path, original: str) -> tuple[str, list[str]]:
    text = original
    edits: list[str] = []

    old_floor = "rotationEulerDeg=float3(-90, 0, 0)"
    count = text.count(old_floor)
    if count != 1:
        raise ValueError(f"{name}: expected exactly one rotated ground quad, found {count}")

    text = text.replace(old_floor, "rotationEulerDeg=float3(0, 0, 0)", 1)
    edits.append("removed the -90 degree X rotation from the named ground quad")

    if name == "GlossyMaterials":
        old = "rotationEulerDeg=float3(0, 15 if index else -15, 0)"
        new = "rotationEulerDeg=float3(180, 15 if index else -15, 0)"

        if text.count(old) != 1:
            raise ValueError("GlossyMaterials: area-emitter transform signature changed")

        text = text.replace(old, new, 1)
        edits.append("oriented both ceiling-emitter quad normals downward toward the scene")
    elif name == "ReflectiveTransitHall":
        old = "rotationEulerDeg=float3(0, 0, 0)))\n    sceneBuilder.addMeshInstance(node, emitter_mesh)"
        new = "rotationEulerDeg=float3(180, 0, 0)))\n    sceneBuilder.addMeshInstance(node, emitter_mesh)"

        if text.count(old) != 1:
            raise ValueError("ReflectiveTransitHall: ceiling light-card transform signature changed")

        text = text.replace(old, new, 1)
        edits.append("oriented ceiling light-card quad normals downward toward the corridor")
    elif name == "ChiaroscuroStudio":
        old = "rotationEulerDeg=float3(0, (index * 2 - 1) * 18.0, 0)))"
        new = "rotationEulerDeg=float3(180, (index * 2 - 1) * 18.0, 0)))"

        if text.count(old) != 1:
            raise ValueError("ChiaroscuroStudio: emitter-card transform signature changed")

        text = text.replace(old, new, 1)
        edits.append("oriented overhead emissive-card quad normals downward toward the studio")

    if name in {"DynamicOcclusion", "GlossyMaterials"}:
        expression, path = _environment_path_assignment(text, name)
        if path == _LEGACY_ENVIRONMENT_PATH:
            components = [
                node for node in ast.walk(expression)
                if isinstance(node, ast.Constant) and node.value == "final_extension"
            ]

            if len(components) != 1:
                raise ValueError(f"{name}: legacy environment-map path is ambiguous")

            component = components[0]
            if not isinstance(component, ast.Constant):
                raise ValueError(f"{name}: expected a string literal in the environment-map path")

            text = _replace_string_node(text, component, "assets")
            edits.append("updated the generated environment-map path to the public asset location")

            _, normalized_path = _environment_path_assignment(text, name)

            if normalized_path != _SHARED_ENVIRONMENT_PATH:
                raise ValueError(f"{name}: environment-map path normalization failed")
        elif path != _SHARED_ENVIRONMENT_PATH:
            raise ValueError(f"{name}: generated environment-map path changed")

    header = (
        f"# Geometry-corrected scene variant v2, created 2026-11-16.\n"
        f"# Source: {source.relative_to(ROOT).as_posix()}\n"
        "# Original scene definition and outputs remain unchanged.\n"
    )

    return header + text, edits


def corrected_moving_gallery() -> list[dict]:
    scene_source = ROOT / MOVING_GALLERY["scene"]
    usd_source = ROOT / MOVING_GALLERY["usd"]
    scene_raw, usd_raw = scene_source.read_bytes(), usd_source.read_bytes()
    scene_text, usd_text = scene_raw.decode("utf-8-sig"), usd_raw.decode("utf-8-sig")

    old_path = "'scene_expansion_12' / 'moving_occlusion.usda'"
    new_path = "'assets' / 'moving_occlusion.usda'"

    if scene_text.count(old_path) != 1:
        raise ValueError("MovingOcclusionGallery scene default USD path changed")

    scene_text = scene_text.replace(old_path, new_path, 1)
    scene_out = (
        "# Geometry-corrected scene variant v2, created 2026-11-16.\n"
        "# Original scene and experiment outputs remain unchanged.\n" + scene_text
    ).encode("utf-8")

    old_scale = "double3 xformOp:scale = (12, 1, 12)"

    if usd_text.count(old_scale) != 1:
        raise ValueError("MovingOcclusionGallery ground scale signature changed")

    # Preserve the ground's top at y=0 while reducing its thickness from 1 to
    # 0.1 scene units; moving-object bottoms are at y=0 in the source USD.
    usd_text = usd_text.replace(old_scale, "double3 xformOp:scale = (12, 0.1, 12)", 1)

    if not usd_text.startswith("#usda 1.0"):
        raise ValueError("MovingOcclusionGallery USD version declaration is missing")

    usd_text = usd_text.replace(
        "#usda 1.0\n",
        "#usda 1.0\n# Geometry-corrected scene asset v2, created 2026-11-16.\n"
        "# Ground top is y=0; source occluder bottoms are y=0.\n",
        1,
    )

    usd_out = usd_text.encode("utf-8")
    scene_dst = OUT / "moving_occlusion_gallery.pyscene"
    usd_dst = OUT / "assets" / "moving_occlusion.usda"

    for path, payload in ((scene_dst, scene_out), (usd_dst, usd_out)):
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different variant: {path}")

        path.write_bytes(payload)

    return [
        {
            "scene_id": "MovingOcclusionGallery",
            "asset_role": "scene_definition",
            "version": "geometry_v2_candidate",
            "source_path": MOVING_GALLERY["scene"],
            "source_sha256": hash_bytes(scene_raw),
            "variant_path": scene_dst.relative_to(ROOT).as_posix(),
            "variant_sha256": hash_bytes(scene_out),
            "confirmed_source_error": (
                "The source ground is a cube with top at y=0.45, while animated occluder bottoms are at y=0; "
                "the objects intersect the ground by 0.45 units."
            ),
            "edits": ["redirected the scene to the versioned corrected USD geometry asset"],
            "runtime_validation": "PENDING",
            "scientific_outputs": "NONE_GENERATED_BY_THIS_SCRIPT",
        },
        {
            "scene_id": "MovingOcclusionGallery",
            "asset_role": "USD_geometry_and_animation",
            "version": "geometry_v2_candidate",
            "source_path": MOVING_GALLERY["usd"],
            "source_sha256": hash_bytes(usd_raw),
            "variant_path": usd_dst.relative_to(ROOT).as_posix(),
            "variant_sha256": hash_bytes(usd_out),
            "confirmed_source_error": (
                "The source ground is a cube with top at y=0.45, while animated occluder bottoms are at y=0; "
                "the objects intersect the ground by 0.45 units."
            ),
            "edits": ["reduced ground thickness to 0.1 units and kept its top surface at y=0"],
            "runtime_validation": "PENDING",
            "scientific_outputs": "NONE_GENERATED_BY_THIS_SCRIPT",
        },
    ]


def _environment_path_assignment(source_text: str, name: str) -> tuple[ast.expr, tuple[str, ...]]:
    tree = ast.parse(source_text, filename=f"<{name}>", mode="exec")
    assignments: list[ast.expr] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "environment_path"
            for target in node.targets
        ):
            assignments.append(node.value)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "environment_path"
            and node.value is not None
        ):
            assignments.append(node.value)

    if len(assignments) != 1:
        raise ValueError(f"{name}: expected exactly one environment_path assignment, found {len(assignments)}")

    def path_parts(expression: ast.expr) -> tuple[str, ...]:
        if isinstance(expression, ast.Name) and expression.id == "project_root":
            return ()

        if (
            isinstance(expression, ast.BinOp)
            and isinstance(expression.op, ast.Div)
            and isinstance(expression.right, ast.Constant)
            and type(expression.right.value) is str
        ):
            return path_parts(expression.left) + (expression.right.value,)

        raise ValueError(f"{name}: generated environment-map path changed")

    return assignments[0], path_parts(assignments[0])


def _replace_string_node(source_text: str, node: ast.Constant, replacement: str) -> str:
    lines = source_text.splitlines(keepends=True)

    if node.end_lineno is None or node.end_col_offset is None:
        raise ValueError("Environment-map path literal has no complete source location")

    start_character = _ast_column_to_character(lines[node.lineno - 1], node.col_offset)
    end_character = _ast_column_to_character(lines[node.end_lineno - 1], node.end_col_offset)

    matches = []

    for token in tokenize.generate_tokens(io.StringIO(source_text).readline):
        if (
            token.type == tokenize.STRING
            and token.start == (node.lineno, start_character)
            and token.end == (node.end_lineno, end_character)
        ):
            matches.append(token)

    if len(matches) != 1 or ast.literal_eval(matches[0].string) != node.value:
        raise ValueError("Environment-map path literal is not a unique string token")

    offsets = [0]

    for line in lines:
        offsets.append(offsets[-1] + len(line))

    token = matches[0]
    start = offsets[token.start[0] - 1] + token.start[1]
    end = offsets[token.end[0] - 1] + token.end[1]
    return source_text[:start] + repr(replacement) + source_text[end:]


def _ast_column_to_character(line: str, byte_column: int) -> int:
    return len(line.encode("utf-8")[:byte_column].decode("utf-8"))


if __name__ == "__main__":
    main()
