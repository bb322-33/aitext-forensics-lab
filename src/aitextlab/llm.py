"""DeepSeek（OpenAI 兼容）客户端：文件缓存 + 失败重试 + 断点续跑。

缓存以 请求内容的 sha256 命名，相同请求（含 temperature/model）直接命中，
重复运行实验不会产生重复 API 调用。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .config import deepseek_api_key, deepseek_base_url, load_config
from .io_utils import sha1_text
from .paths import LLM_CACHE_DIR


class LLMUnavailable(RuntimeError):
    """未配置 API Key 或服务不可用。"""


class CachedLLMClient:
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        cfg = load_config()
        self.model = model or cfg["llm"]["model"]
        self.base_url = (base_url or deepseek_base_url(cfg)).rstrip("/")
        self.api_key = api_key or deepseek_api_key()
        self.cache_dir = Path(cache_dir or LLM_CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = cfg["llm"]["timeout_sec"]
        self.max_retries = cfg["llm"]["max_retries"]
        self.calls = 0
        self.cache_hits = 0
        self.errors = 0

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _cache_path(self, payload: Dict[str, Any]) -> Path:
        key = sha1_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return self.cache_dir / f"{key}.json"

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1200,
        response_json: bool = False,
        tag: str = "",
    ) -> str:
        """返回助手文本；优先读缓存。失败重试耗尽后抛出异常。"""
        if not self.available:
            raise LLMUnavailable("未检测到 DEEPSEEK_API_KEY，跳过 LLM 调用")

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_json:
            payload["response_format"] = {"type": "json_object"}

        cache_file = self._cache_path(payload)
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            self.cache_hits += 1
            return cached["content"]

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"].strip()
                usage = data.get("usage", {})
                record = {
                    "content": content,
                    "tag": tag,
                    "model": self.model,
                    "usage": usage,
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                cache_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                self.calls += 1
                return content
            except Exception as err:  # noqa: BLE001 - 教学脚本需要统一重试
                last_err = err
                wait = min(2**attempt, 20)
                time.sleep(wait)
        self.errors += 1
        raise RuntimeError(f"LLM 调用失败（tag={tag}）: {last_err}")


def parse_json_lenient(text: str) -> Dict[str, Any]:
    """从模型输出中容错提取 JSON 对象。"""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError(f"无法解析为 JSON: {text[:200]}")
