from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"
DATASET_MANIFEST_PATH = ROOT / "datasets" / "manifest.yaml"
STATE_SCHEMA = "research_run_state_v1"
