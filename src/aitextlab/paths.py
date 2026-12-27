"""项目统一路径管理。"""
from pathlib import Path

# src/aitextlab/paths.py -> 项目根目录在上两级
ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "config.json"

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INTERIM_DIR = DATA_DIR / "interim"
LLM_CACHE_DIR = INTERIM_DIR / "llm_cache"

OUTPUTS_DIR = ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
MODELS_DIR = OUTPUTS_DIR / "models"

DOCS_DIR = ROOT / "docs"
APP_DIR = ROOT / "app"

SAMPLES_FILE = PROCESSED_DIR / "samples.jsonl"
VARIANTS_FILE = PROCESSED_DIR / "variants.jsonl"
DETECTIONS_FILE = PROCESSED_DIR / "detections.jsonl"


def ensure_dirs() -> None:
    """确保所有运行期目录存在。"""
    for p in (
        RAW_DIR,
        PROCESSED_DIR,
        INTERIM_DIR,
        LLM_CACHE_DIR,
        TABLES_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
        MODELS_DIR,
    ):
        p.mkdir(parents=True, exist_ok=True)
