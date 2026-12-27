"""LLM-as-Detector：用大模型以“评审提示词”方式判断 AI 生成概率。

这是一类已被学术界广泛评测、也被部分商业产品采用的路线。
实验中 temperature=0 并使用文件缓存，保证可复现、可断点续跑。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..llm import CachedLLMClient, parse_json_lenient
from .base import BaseDetector

JUDGE_SYSTEM = (
    "你是一名严谨的文本鉴定评审，正在参与 AI 生成文本检测的教学对照实验。"
    "请仅依据文本本身的统计与风格特征判断它由 AI 生成的可能性。"
    "重要校准规则："
    "1) 模板化公文、招聘启事、法律条文、百科条目本身高度程式化，可能是人类写作，"
    "不得仅因格式规整就判为 AI；"
    "2) 口语化、错别字、个人化经历与具体细节会降低 AI 概率，但也可能是刻意改写；"
    "3) 证据不足时给出中间概率，禁止编造作者身份或外部事实。"
    "必须只输出 JSON："
    '{"ai_probability": 0到100的整数, "confidence": "low|medium|high", '
    '"signals": ["简短证据1", "简短证据2"]}'
)


class LLMJudgeDetector(BaseDetector):
    name = "llm_judge"
    display_name = "大模型评审（DeepSeek，提示词检测）"
    kind = "llm"

    def __init__(self, client: Optional[CachedLLMClient] = None,
                 model: Optional[str] = None, threshold: float = 0.5) -> None:
        super().__init__(threshold)
        self.client = client or CachedLLMClient(model=model)
        self.fitted = True  # 提示词检测器无需训练

    @property
    def available(self) -> bool:
        return self.client.available

    def score_text(self, text: str) -> Optional[float]:
        if not self.client.available:
            return None
        try:
            raw = self.client.chat(
                [
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": f"待鉴定文本：\n{text[:3000]}"},
                ],
                temperature=0.0,
                max_tokens=500,
                response_json=True,
                tag="llm_judge",
            )
            data = parse_json_lenient(raw)
            prob = float(data.get("ai_probability", 50))
            return max(0.0, min(1.0, prob / 100.0))
        except Exception:
            return None
