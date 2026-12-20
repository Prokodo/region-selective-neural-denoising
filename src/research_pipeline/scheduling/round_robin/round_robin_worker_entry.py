import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
OUT = Path(
    os.environ.get(
        "RESEARCH_ROUND_ROBIN_OUTPUT_ROOT",
        str(ROOT / "runs/benchmark/round_robin_k4_independent"),
    ),
).resolve()

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .round_robin_policy import RoundRobinCursor

from ...workers import streaming as worker
from .round_robin_policy import rr_select_regions


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"]).resolve()

    if not out_dir.is_relative_to(OUT.resolve()):
        raise ValueError(f"Worker output escapes isolated experiment directory: {out_dir}")

    if job.get("policy") != "RoundRobinK4" or int(job.get("budget_regions", -1)) != 4:
        raise ValueError("Refusing any worker job outside the RoundRobin K=4 contract")

    regions = job["regions_by_halo"].get("48")

    if not regions:
        raise ValueError("H48 core geometry is missing")

    core_ids = tuple(sorted(int(item["region_id"]) for item in regions))
    cursor = RoundRobinCursor(core_ids, budget=4)

    source_select = worker.select_regions
    calls = 0
    warmup_calls = 1 if int(job.get("warmup_groups", 1)) > 0 and len(job.get("frames", [])) > 1 else 0

    def isolated_select(policy, observations, budget, rng, predictor=None):
        nonlocal calls

        if policy != "RoundRobinK4" or int(budget) != 4:
            raise ValueError("Unexpected scheduler invocation")
        # streaming_worker makes one selector call to prepare its GPU warm-up group.
        # Return the first real decision without advancing; frame 25 then uses it.
        if calls < warmup_calls:
            rows = tuple(sorted(int(row.region_id) for row in observations))

            if rows != cursor.core_ids:
                raise ValueError("Warm-up candidate grid mismatch")

            calls += 1
            return cursor.choose(advance=False)

        calls += 1
        return rr_select_regions(policy, observations, budget, rng, predictor, cursor=cursor)

    worker.select_regions = isolated_select
    original_argv = sys.argv

    try:
        sys.argv = ["streaming_worker", "--job", str(args.job.resolve())]
        result = worker.main()
    finally:
        worker.select_regions = source_select
        sys.argv = original_argv

    if calls != warmup_calls + len(job["frames"]) - 1:
        raise RuntimeError(f"Expected {warmup_calls + len(job['frames']) - 1} selector calls, observed {calls}")

    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
