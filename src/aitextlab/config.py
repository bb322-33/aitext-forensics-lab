"""配置与极简 .env 加载（不依赖 python-dotenv）。"""
from __future__ import annotations

import json
import os
from typing import Any, Dict

from .paths import CONFIG_PATH, ROOT


def load_dotenv() -> None:
    """从项目根目录的 .env 读取环境变量（已存在的环境变量不覆盖）。"""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config() -> Dict[str, Any]:
    """加载 config.json。"""
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def deepseek_api_key() -> str | None:
    load_dotenv()
    return os.environ.get("DEEPSEEK_API_KEY") or None


def deepseek_base_url(cfg: Dict[str, Any] | None = None) -> str:
    load_dotenv()
    cfg = cfg or load_config()
    return os.environ.get("DEEPSEEK_BASE_URL") or cfg["llm"]["base_url"]
