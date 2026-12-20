import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .candidate_coverage_runner import _run


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate candidate coverage on exact shared cache snapshots")
    parser.add_argument("--job", required=True, type=Path)

    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    if job.get("mode") == "quality_limit_validation":
        from .candidate_coverage_quality import _run_quality_limit_validation
        _run_quality_limit_validation(job)
    elif job.get("mode") == "denoiser_error_decomposition":
        from .candidate_coverage_decomposition import _run_denoiser_error_decomposition
        _run_denoiser_error_decomposition(job)
    else:
        _run(job)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
