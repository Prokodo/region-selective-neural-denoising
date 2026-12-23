import argparse
import json
import math
import re
from pathlib import Path
from ..core.io import sha256_file


ROOT = Path(__file__).resolve().parents[3]
ANIMATED_PRIMS = ("MovingOccluderA", "MovingOccluderB")
DEFAULT_SOURCE = ROOT / "datasets/scenes/assets/moving_occlusion.usda"
DEFAULT_OUTPUT = ROOT / "runs/benchmark/assets/moving_occlusion_reference.usda"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frames", type=int, nargs="+", default=list(range(24, 40)))
    parser.add_argument("--warmup-frames", type=int, default=2)
    parser.add_argument("--passes-per-batch", type=int, default=16)

    args = parser.parse_args(argv)
    result = prepare(
        args.source,
        args.output,
        args.frames,
        args.warmup_frames,
        args.passes_per_batch,
    )

    print(json.dumps(result, indent=2))
    return 0


def prepare(
    source: Path,
    output: Path,
    frame_ids: list[int],
    warmup_frames: int,
    spp_passes_per_batch: int,
) -> dict:
    output = output.resolve()
    source = source.resolve(strict=True)
    source_text = source.read_text(encoding="utf-8")
    retimed_text, metadata = retime_usd(source_text, frame_ids, warmup_frames, spp_passes_per_batch)

    metadata["source_path"] = str(source)
    metadata["output_path"] = str(output)
    metadata["source_sha256"] = sha256_file(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.read_text(encoding="utf-8") != retimed_text:
            raise FileExistsError(f"Refusing to overwrite a different prepared USD asset: {output}")
    else:
        output.write_text(retimed_text, encoding="utf-8", newline="\n")

    metadata["output_sha256"] = sha256_file(output)
    metadata_path = output.with_suffix(output.suffix + ".manifest.json")
    metadata_bytes = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8") + b"\n"

    if metadata_path.exists() and metadata_path.read_bytes() != metadata_bytes:
        raise FileExistsError(f"Refusing to overwrite a different animation manifest: {metadata_path}")

    if not metadata_path.exists():
        metadata_path.write_bytes(metadata_bytes)

    return {**metadata, "manifest_path": str(metadata_path), "manifest_sha256": sha256_file(metadata_path)}


def retime_usd(
    source_text: str,
    frame_ids: list[int],
    warmup_frames: int = 2,
    spp_passes_per_batch: int = 16,
) -> tuple[str, dict]:
    """Retiming animated prims so each captured pose stays fixed while accumulating.

    Each logical frame receives identical endpoint samples spanning its warm-up
    and 16-pass interval. The returned metadata records the source and rewritten
    samples needed to audit the runtime-frame mapping.
    """
    if not frame_ids or frame_ids != sorted(set(frame_ids)):
        raise ValueError("frame_ids must be nonempty, unique, and ordered")

    if warmup_frames < 2 or spp_passes_per_batch != 16:
        raise ValueError("The existing capture contract requires >=2 warm-up frames and 16 passes per batch")

    prim_records = {}
    result = source_text
    span = warmup_frames + 2 * spp_passes_per_batch
    for prim_name in ANIMATED_PRIMS:
        start, end = _prim_block(result, prim_name)

        block = result[start:end]
        source_samples = _read_translate_samples(block, prim_name)
        property_match = re.search(r"double3\s+xformOp:translate\.timeSamples\s*=\s*\{(.*?)\n\s*}", block, flags=re.DOTALL)
        assert property_match is not None

        rows = []
        # Identical endpoint samples keep each pose fixed during accumulation.
        for pose_index, source_frame in enumerate(frame_ids):
            value = _evaluate(source_samples, source_frame)
            pose_start = pose_index * span
            pose_end = pose_start + span - 1
            rows.extend(((pose_start, value), (pose_end, value)))

        sample_text = "\n".join(
            f"            {time_code}: ({value[0]:.9g}, {value[1]:.9g}, {value[2]:.9g}),"
            for time_code, value in rows
        )

        replacement = "double3 xformOp:translate.timeSamples = {\n" + sample_text + "\n        }"
        block = block[:property_match.start()] + replacement + block[property_match.end():]
        result = result[:start] + block + result[end:]
        prim_records[prim_name] = {"source_time_samples": [[t, list(v)] for t, v in source_samples], "retimed_samples": [[t, list(v)] for t, v in rows]}

    metadata = {
        "schema": "scene_expansion_12_retimed_usd_animation_v1",
        "source_frame_ids": frame_ids,
        "warmup_frames_per_pose": warmup_frames,
        "accumulation_passes_per_realization": spp_passes_per_batch,
        "runtime_frames_per_pose": span,
        "geometry_pose_is_constant_during_accumulation": True,
        "moving_prims": prim_records,
    }

    return result, metadata


def _prim_block(text: str, prim_name: str) -> tuple[int, int]:
    marker = f'def Xform "{prim_name}"'
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"Animated USD prim is missing: {prim_name}")

    brace = text.find("{", start)
    if brace < 0:
        raise ValueError(f"Malformed USD prim block: {prim_name}")

    depth = 0
    quoted = False
    escaped = False
    for index in range(brace, len(text)):
        char = text[index]

        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False

            continue

        if char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1

            if depth == 0:
                return start, index + 1

    raise ValueError(f"Unclosed USD prim block: {prim_name}")


def _read_translate_samples(
    block: str,
    prim_name: str,
) -> list[tuple[float, tuple[float, float, float]]]:
    match = re.search(r"double3\s+xformOp:translate\.timeSamples\s*=\s*\{(.*?)\n\s*}", block, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Animated translate samples are missing: {prim_name}")

    samples = []
    for time_text, vector_text in re.findall(r"([-+]?\d+(?:\.\d+)?)\s*:\s*\(([^)]*)\)", match.group(1)):
        values = tuple(float(part.strip()) for part in vector_text.split(","))

        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Invalid translation sample for {prim_name}: {vector_text}")

        samples.append((float(time_text), values))

    if len(samples) < 2 or samples != sorted(samples, key=lambda row: row[0]):
        raise ValueError(f"Expected ordered animated translation samples: {prim_name}")

    return samples


def _evaluate(samples: list[tuple[float | int, tuple[float | int, float | int, float | int]]], frame: int) -> (
    tuple[float | int, float | int, float | int] | tuple[float | int, ...]
):
    if frame <= samples[0][0]:
        return samples[0][1]

    if frame >= samples[-1][0]:
        return samples[-1][1]

    for (t0, v0), (t1, v1) in zip(samples, samples[1:]):
        if t0 <= frame <= t1:
            alpha = (frame - t0) / (t1 - t0)
            return tuple(a + alpha * (b - a) for a, b in zip(v0, v1))

    raise AssertionError("Interpolation interval was not found")



if __name__ == "__main__":
    raise SystemExit(main())
