import json
from pathlib import Path
from ..core.io import sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "runs/reference_512spp/reports"
E = ROOT / "results/reference_512spp"
DATA = None


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def write(name: str, text: str):
    R.mkdir(parents=True, exist_ok=True)

    (R / name).write_text(text.strip() + "\n", encoding="utf-8")


def fmt(x, n=6):
    return "missing" if x is None else f"{x:.{n}g}"


def main():
    global DATA

    if DATA is None:
        DATA = json.loads((R / "publication_numbers_revalidated_512spp_final.json").read_text(encoding="utf-8"))

    graph = {
        "schema": "reference_dependent_experiment_dependency_graph_v1",
        "reference_id": DATA["experiment_id"],
        "reference_design_fingerprint": DATA["reference_design_fingerprint"],
        "nodes": [
            {"name": "raw noisy/AOV inputs", "reference_dependent": False},
            {"name": "OIDN FullRUN and Age/Motion saved images", "reference_dependent": False},
            {"name": "FeaturePredictor labels/models", "reference_dependent": True},
            {"name": "FeaturePredictor streaming images", "reference_dependent": True},
            {"name": "OptiX saved outputs", "reference_dependent": False},
            {"name": "historical OIDN timing", "reference_dependent": False},
            {"name": "historical OptiX timing", "reference_dependent": False},
            {"name": "full 58,320-row oracle image grid", "reference_dependent": True},
            {"name": "restricted 270-state oracle subset", "reference_dependent": True},
            {"name": "fixed-action decomposition", "reference_dependent": True},
        ],
    }
    R.mkdir(parents=True, exist_ok=True)
    graph_path = R / "reference_revalidation_dependency_graph.json"

    graph_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest_paths = [
        R / "publication_numbers_revalidated_512spp_final.json",
        R / "publication_numbers_revalidated_512spp_final.md",
        R / "publication_numbers_revalidated_512spp_final.sha256",
        graph_path,
        E / "tables/quality_frames_512spp.csv",
        E / "tables/actions_512spp.csv",
        E / "tables/quality_trajectory_summary_512spp.csv",
        E / "tables/matched_decomposition_sample_512spp.csv",
        ROOT / "results/oracle/tables/reference_512spp/oracle_revalidation/one_step_action_revalidation_512spp.csv",
        ROOT / "results/oracle/tables/reference_512spp/oracle_cross_reference/cross_reference_oracle_actions.csv",
        E / "tables/reference_sensitivity/saved_image_reference_sensitivity.csv",
        E / "tables/reference_sensitivity/paired_method_reference_sensitivity.csv",
        E / "tables/optix_quality_revalidation/optix_quality_512spp.csv",
        E / "tables/cross_backend_fullrun_quality_matched_frames_512spp.csv",
        ROOT / "src/research_pipeline/reference/finalize.py",
        ROOT / "src/research_pipeline/reference/reports.py",
    ]
    manifest = R / "SHA256SUMS_REVALIDATED_512SPP.txt"

    manifest.write_text(
        "".join(f"{sha(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in manifest_paths),
        encoding="ascii",
    )

    print(f"Generated integrity manifest: {manifest}")


if __name__ == "__main__":
    main()
