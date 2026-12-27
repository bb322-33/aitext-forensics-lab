"""步骤 02：调用 DeepSeek 生成多体裁 AI 作文语料（无 Key 时安全跳过）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextlab.config import load_config  # noqa: E402
from aitextlab.generation import generate_llm_essays  # noqa: E402
from aitextlab.llm import CachedLLMClient, LLMUnavailable  # noqa: E402
from aitextlab.paths import ensure_dirs  # noqa: E402


def main(argv=None) -> int:
    ensure_dirs()
    cfg = load_config()
    client = CachedLLMClient()
    if not client.available:
        print("[02] 未配置 DEEPSEEK_API_KEY，跳过 LLM 作文生成（HC3 与确定性实验仍可运行）。")
        return 0
    try:
        rows = generate_llm_essays(cfg, client)
    except LLMUnavailable as e:
        print(f"[02] 跳过：{e}")
        return 0
    print(f"[02] LLM 作文样本共 {len(rows)} 条；新调用={client.calls}，缓存命中={client.cache_hits}，错误={client.errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
