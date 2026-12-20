import ast
import io
import tempfile
import tokenize
import unittest
from pathlib import Path

from src.research_pipeline import cli as repository_cli
from src.research_pipeline.data.scene_integrity import (
    _read_scene_registry_record,
    canonical_ast_sha256,
    classify_historical_scene_source,
    historical_scene_identities,
)
from tests.support import sha256_file


def _token_offsets(source: str, token: tokenize.TokenInfo) -> tuple[int, int]:
    lines = source.splitlines(keepends = True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))

    return (
        starts[token.start[0] - 1] + token.start[1],
        starts[token.end[0] - 1] + token.end[1],
    )


def _replace_string_value(source: str, old_value: str, new_value: str) -> str:
    matches = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.STRING:
            continue

        try:
            value = ast.literal_eval(token.string)
        except (SyntaxError, ValueError):
            continue

        if type(value) is str and value == old_value:
            matches.append(token)

    if len(matches) != 1:
        raise AssertionError(f"Expected one string literal {old_value!r}, found {len(matches)}")

    start, end = _token_offsets(source, matches[0])
    return source[:start] + repr(new_value) + source[end:]


def _quote_mutation(source: str) -> tuple[str, str, str, str]:
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        raw = token.string
        if token.type != tokenize.STRING or not raw or raw[0] not in "'\"":
            continue
        if raw.startswith(("'''", '\"\"\"')):
            continue

        try:
            value = ast.literal_eval(raw)
        except (SyntaxError, ValueError):
            continue

        if type(value) is not str or "\\" in value:
            continue

        old_quote = raw[0]
        new_quote = '"' if old_quote == "'" else "'"
        if new_quote in value:
            continue

        start, end = _token_offsets(source, token)
        replacement = new_quote + value + new_quote
        return source[:start] + replacement + source[end:], value, old_quote, new_quote

    raise AssertionError("Scene has no safe plain string literal for quote-style testing")


def _environment_path_parts(source: str) -> tuple[str, ...]:
    tree = ast.parse(source, mode = "exec")
    assignments = [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "environment_path"
          for target in node.targets)
    ]

    if len(assignments) != 1:
        raise AssertionError(f"Expected one environment_path assignment, found {len(assignments)}")

    def parts(node):
        if isinstance(node, ast.Name) and node.id == "project_root":
            return ()

        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant)
            and type(node.right.value) is str
        ):
            return parts(node.left) + (node.right.value,)

        raise AssertionError("Unexpected environment_path expression")

    return parts(assignments[0])


class SceneSourceIntegrityTests(unittest.TestCase):
    def test_historical_scene_ast_gate_accepts_style_and_rejects_semantic_changes(self):
        root = repository_cli.ROOT
        rows = []
        for scene_identity in sorted(historical_scene_identities()):
            source = _read_scene_registry_record(scene_identity)
            rows.append({
                "scene_identity": scene_identity,
                "path": source["path"],
                "historical_sha256": source["historical_source_sha256"],
                "historical_ast_sha256": source["historical_source_ast_sha256"],
                "ast_sha256": source["current_ast_sha256"],
            })

        self.assertEqual(len(rows), 3)

        for row in rows:
            source_path = root / row["path"]
            original_bytes = source_path.read_bytes()
            original = original_bytes.decode("utf-8-sig")
            with self.subTest(scene = row["scene_identity"]), tempfile.TemporaryDirectory() as temp:
                quote_changed, literal_value, original_quote, changed_quote = _quote_mutation(original)

                self.assertNotEqual(original_quote, changed_quote)
                self.assertNotEqual(quote_changed.encode("utf-8"), original_bytes)
                string_values = [
                    ast.literal_eval(token.string)
                    for token in tokenize.generate_tokens(io.StringIO(quote_changed).readline)
                    if token.type == tokenize.STRING
                ]

                self.assertIn(literal_value, string_values)
                self.assertEqual(canonical_ast_sha256(original_bytes), canonical_ast_sha256(quote_changed.encode("utf-8")))

                # Exercise a comment change, blank-line formatting, and CRLF
                # without changing the parsed syntax tree.
                formatted = "# formatting-only test comment\n\n" + quote_changed.replace("\n", "\n")
                formatted_bytes = formatted.encode("utf-8")

                self.assertNotEqual(formatted_bytes, original_bytes)
                self.assertEqual(canonical_ast_sha256(original_bytes), canonical_ast_sha256(formatted_bytes))
                candidate = Path(temp) / source_path.name
                candidate.write_bytes(formatted_bytes)
                result = classify_historical_scene_source(
                    candidate, row["scene_identity"],
                    historical_sha256 = row["historical_sha256"],
                    historical_ast_sha256 = row["historical_ast_sha256"],
                    ast_sha256 = row["ast_sha256"],
                )

                self.assertEqual(result["status"], "AST_EQUIVALENT_SOURCE_BYTES_CHANGED")
                self.assertFalse(result["exact_byte_reproduction"])
                self.assertFalse(result["render_equivalence_proven"])
                self.assertNotEqual(result["current_sha256"], result["historical_sha256"])

                syntax_error = Path(temp) / "syntax_error.pyscene"
                syntax_error.write_text(original + "\nif:\n", encoding = "utf-8")
                with self.assertRaises(SyntaxError):
                    classify_historical_scene_source(
                        syntax_error, row["scene_identity"],
                        historical_sha256 = row["historical_sha256"],
                        historical_ast_sha256 = row["historical_ast_sha256"],
                        ast_sha256 = row["ast_sha256"]
                    )

                structural_change = Path(temp) / "structure_changed.pyscene"
                structural_change.write_text(original + "\nsceneBuilder.extra = True\n", encoding = "utf-8")
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    classify_historical_scene_source(
                        structural_change, row["scene_identity"],
                        historical_sha256 = row["historical_sha256"],
                        historical_ast_sha256 = row["historical_ast_sha256"],
                        ast_sha256 = row["ast_sha256"]
                    )

        dynamic = next(row for row in rows if row["scene_identity"].endswith("dynamic_occlusion"))
        original = (root / dynamic["path"]).read_text(encoding = "utf-8-sig")
        semantic_mutations = {
            "numeric_parameter": original.replace(
                "environment.intensity = 0.8", "environment.intensity = 0.81", 1
            ),
            "geometry": original.replace(
                "rotationEulerDeg=float3(-90, 0, 0)",
                "rotationEulerDeg=float3(-89, 0, 0)", 1,
            ),
            "unauthorized_path": _replace_string_value(original, "assets", "unregistered_assets"),
        }

        with tempfile.TemporaryDirectory() as temp:
            for name, changed_source in semantic_mutations.items():
                with self.subTest(semantic_change = name):
                    self.assertNotEqual(changed_source, original)
                    candidate = Path(temp) / f"{name}.pyscene"
                    candidate.write_text(changed_source, encoding = "utf-8")
                    with self.assertRaisesRegex(ValueError, "incompatible"):
                        classify_historical_scene_source(
                            candidate, dynamic["scene_identity"],
                            historical_sha256 = dynamic["historical_sha256"],
                            historical_ast_sha256 = dynamic["historical_ast_sha256"],
                            ast_sha256 = dynamic["ast_sha256"])

            candidate = Path(temp) / "unregistered.pyscene"
            candidate.write_text(original, encoding = "utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown historical scene identity"):
                classify_historical_scene_source(
                    candidate, "original_geometry.unregistered",
                    historical_sha256 = dynamic["historical_sha256"],
                    historical_ast_sha256 = dynamic["historical_ast_sha256"],
                    ast_sha256 = dynamic["ast_sha256"])

            with self.assertRaisesRegex(ValueError, "Incorrect historical SHA-256"):
                classify_historical_scene_source(
                    candidate, dynamic["scene_identity"],
                    historical_sha256 = "0" * 64,
                    historical_ast_sha256 = dynamic["historical_ast_sha256"],
                    ast_sha256 = dynamic["ast_sha256"])

    def test_consolidated_scene_tree_keeps_original_and_corrected_variants_distinct(self):
        root = repository_cli.ROOT
        scene_root = root / "datasets/scenes"
        expected = {
            "chiaroscuro_studio.pyscene",
            "dynamic_occlusion.pyscene",
            "dynamic_occlusion_original.pyscene",
            "filigree_workshop.pyscene",
            "glossy_materials.pyscene",
            "glossy_materials_original.pyscene",
            "hf_geometry.pyscene",
            "hf_geometry_original.pyscene",
            "irregular_atrium.pyscene",
            "layered_mesa_vista.pyscene",
            "moving_occlusion_gallery.pyscene",
            "reflective_transit_hall.pyscene",
        }

        scenes = {path.name for path in scene_root.glob("*.pyscene")}
        self.assertSetEqual(scenes, expected)

        self.assertFalse((scene_root / "original_geometry").exists())
        for path in scene_root.glob("*.pyscene"):
            with self.subTest(scene = path.name):
                canonical_ast_sha256(path.read_bytes())

        for scene in ("dynamic_occlusion", "glossy_materials", "hf_geometry"):
            corrected = scene_root / f"{scene}.pyscene"
            original = scene_root / f"{scene}_original.pyscene"
            self.assertNotEqual(canonical_ast_sha256(corrected.read_bytes()),
                canonical_ast_sha256(original.read_bytes()))

        hdr = scene_root / "assets/procedural_environment.hdr"
        usd = scene_root / "assets/moving_occlusion.usda"
        self.assertEqual(sha256_file(hdr), "f4ba62cd16da57bc9e75d1fa78b1e0a6ddcd9a1f74b0df4eee5f4777f4400553")
        self.assertEqual(sha256_file(usd), "95453830EB7BED3EA59550A389526F6E2A546E8ED87FCBE6E5637BD1B18D2173".lower())

        from src.research_pipeline.data.geometry_corrections import correct

        original = scene_root / "dynamic_occlusion_original.pyscene"
        corrected, _ = correct("DynamicOcclusion", original, original.read_text(encoding = "utf-8"))
        self.assertEqual(
            _environment_path_parts(corrected),
            ("datasets", "scenes", "assets", "procedural_environment.hdr"),
        )
        self.assertNotEqual(canonical_ast_sha256(original.read_bytes()), canonical_ast_sha256(corrected))

    def test_geometry_correction_accepts_current_and_historical_hdr_paths(self):
        from src.research_pipeline.data.geometry_corrections import correct

        root = repository_cli.ROOT
        source = root / "datasets/scenes/dynamic_occlusion_original.pyscene"
        original = source.read_text(encoding = "utf-8-sig")
        current_expression = "(\n    project_root / \"datasets\" / \"scenes\" / \"assets\" / " "\"procedural_environment.hdr\"\n)"
        self.assertIn(current_expression, original)

        current_output, current_edits = correct("DynamicOcclusion", source, original)
        shared_path = ("datasets", "scenes", "assets", "procedural_environment.hdr")

        self.assertEqual(_environment_path_parts(current_output), shared_path)
        self.assertIn("rotationEulerDeg=float3(0, 0, 0)", current_output)
        self.assertNotIn("environment-map path", " ".join(current_edits))

        single_quoted_current = original.replace(
            current_expression,
            "(\n    project_root / 'datasets' / 'scenes' / 'assets' / 'procedural_environment.hdr'\n)",
            1,
        )
        single_output, _ = correct("DynamicOcclusion", source, single_quoted_current)

        self.assertEqual(_environment_path_parts(single_output), shared_path)
        legacy_multiline = original.replace(
            current_expression,
            "(\n    project_root\n    / 'datasets'\n    / \"scenes\"\n    / 'final_extension'\n"
            "    / \"procedural_environment.hdr\"\n)",
            1,
        )

        self.assertNotEqual(legacy_multiline, original)
        legacy_output, legacy_edits = correct("DynamicOcclusion", source, legacy_multiline)

        self.assertEqual(_environment_path_parts(legacy_output), shared_path)
        self.assertIn("updated the generated environment-map path to the public asset location", legacy_edits)
        self.assertNotEqual(canonical_ast_sha256(legacy_multiline), canonical_ast_sha256(legacy_output))

    def test_geometry_correction_rejects_unknown_or_ambiguous_hdr_paths(self):
        from src.research_pipeline.data.geometry_corrections import correct

        root = repository_cli.ROOT
        source = root / "datasets/scenes/dynamic_occlusion_original.pyscene"
        original = source.read_text(encoding = "utf-8-sig")
        unknown = _replace_string_value(original, "assets", "private_assets")
        with self.assertRaisesRegex(ValueError, "generated environment-map path changed"):
            correct("DynamicOcclusion", source, unknown)

        ambiguous = original + (
            "\nenvironment_path = project_root / 'datasets' / 'scenes' / 'assets' "
            "/ 'procedural_environment.hdr'\n"
        )
        with self.assertRaisesRegex(ValueError, "expected exactly one environment_path assignment"):
            correct("DynamicOcclusion", source, ambiguous)


if __name__ == "__main__":
    unittest.main()
