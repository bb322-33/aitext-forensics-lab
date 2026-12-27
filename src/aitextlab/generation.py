"""用 DeepSeek 生成多体裁“AI 写作”样本（带断点续跑）。

这些样本与 HC3 中的 ChatGPT 答案互补：覆盖中国大学生常见作业体裁，
作为跨模型、跨体裁的 OOD 攻击/检测评测对象。所有文本均明确标记 label=ai。
"""
from __future__ import annotations

from typing import Any, Dict, List

from .io_utils import read_jsonl, write_jsonl
from .llm import CachedLLMClient, LLMUnavailable
from .paths import PROCESSED_DIR

ESSAY_SYSTEM = (
    "你正在配合一个关于 AI 文本检测的教学科研项目，需要生成实验语料。"
    "请按用户给出的题目与体裁要求写一篇中文短文，直接输出正文，"
    "不要解释、不要标题、不要使用 Markdown 代码块。"
)


def essay_sample_id(genre_key: str, idx: int) -> str:
    return f"llm_{genre_key}_{idx:02d}"


def generate_llm_essays(cfg: Dict[str, Any], client: CachedLLMClient | None = None) -> List[Dict[str, Any]]:
    client = client or CachedLLMClient(model=cfg["llm"]["model"])
    if not client.available:
        raise LLMUnavailable("未配置 DEEPSEEK_API_KEY，跳过 LLM 作文生成")

    out_path = PROCESSED_DIR / "samples_llm.jsonl"
    existing = {r["sample_id"]: r for r in read_jsonl(out_path)}
    ecfg = cfg["llm_essays"]
    n_per = ecfg["n_per_genre"]

    for genre in ecfg["genres"]:
        for i in range(1, n_per + 1):
            sid = essay_sample_id(genre["key"], i)
            if sid in existing:
                continue
            # 同体裁多篇用不同的随机化要求，降低重复度
            angle = [
                "请选取一个具体的小切口展开，避免空泛。",
                "请使用两到三个具体场景或细节支撑观点。",
                "请采用与常见模板不同的叙述顺序。",
                "请适当使用设问、对比等修辞。",
            ][i % 4]
            text = client.chat(
                [
                    {"role": "system", "content": ESSAY_SYSTEM},
                    {"role": "user", "content": genre["prompt"] + angle},
                ],
                temperature=cfg["llm"]["temperature_gen"],
                max_tokens=cfg["llm"]["max_tokens"],
                tag=f"essay_{genre['key']}",
            )
            text = text.strip().strip("`").removeprefix("html").strip()
            row = {
                "sample_id": sid,
                "source": "llm_generated",
                "domain": genre["key"],
                "genre": genre["name"],
                "label": "ai",
                "text": text,
                "prompt": genre["prompt"],
                "model": client.model,
                "split": "ood_gen",
                "provenance": f"DeepSeek {client.model} 按教学提示词生成的实验语料",
            }
            existing[sid] = row
            write_jsonl(out_path, list(existing.values()))

    rows = list(existing.values())
    write_jsonl(out_path, rows)
    return rows
