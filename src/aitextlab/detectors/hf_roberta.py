"""开源中文 AI 文本检测器适配器：Hello-SimpleAI/chatgpt-detector-roberta-chinese。

模型主页：https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta-chinese
（经 hf-mirror 镜像下载）。它是在 HC3-Chinese 等语料上微调的 RoBERTa 序列分类器，
代表“开源神经检测器”路线。torch/transformers 未安装或模型下载失败时自动跳过，
不影响其余实验复现。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from .base import BaseDetector


class HFRobertaDetector(BaseDetector):
    name = "hf_roberta_zh"
    display_name = "开源中文 RoBERTa 检测器（Hello-SimpleAI）"
    kind = "neural"

    def __init__(self, model_id: str = "Hello-SimpleAI/chatgpt-detector-roberta-chinese",
                 endpoint: str = "https://hf-mirror.com", max_length: int = 384,
                 threshold: float = 0.5) -> None:
        super().__init__(threshold)
        self.model_id = model_id
        self.endpoint = endpoint
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.ai_label_idx: Optional[int] = None
        self._load_error: Optional[str] = None

    def load(self) -> "HFRobertaDetector":
        if self.model is not None:
            return self
        os.environ.setdefault("HF_ENDPOINT", self.endpoint)
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as e:  # noqa: BLE001
            self._load_error = f"依赖不可用: {type(e).__name__}: {e}"
            return self

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
            self.model.eval()
            id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
            # 找到表示 AI/ChatGPT/机器生成 的类别
            candidates = [i for i, lab in id2label.items()
                          if any(k in lab for k in ("chatgpt", "ai", "machine", "fake", "generated", "1"))]
            if candidates:
                self.ai_label_idx = candidates[-1]
            else:
                # 常见二分类约定：label 1 为 AI
                self.ai_label_idx = 1 if self.model.config.num_labels == 2 else self.model.config.num_labels - 1
            self.fitted = True
        except Exception as e:  # noqa: BLE001
            self._load_error = f"模型加载失败: {type(e).__name__}: {str(e)[:300]}"
            self.model = None
        return self

    @property
    def available(self) -> bool:
        return self.model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def score_many(self, texts: List[str]) -> List[Optional[float]]:
        if self.model is None:
            self.load()
        if self.model is None:
            return [None] * len(texts)
        import torch
        out_scores: List[Optional[float]] = []
        bs = 16
        for i in range(0, len(texts), bs):
            batch = [t or "" for t in texts[i : i + bs]]
            enc = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)
            for row in probs:
                out_scores.append(float(row[self.ai_label_idx]))
        return out_scores

    def score_text(self, text: str) -> Optional[float]:
        return self.score_many([text])[0]
