"""检测器统一接口：输出 P(AI) 分数（0~1）与二分类预测（1=AI）。"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional


class BaseDetector:
    name: str = "base"
    display_name: str = "基础检测器"
    kind: str = "rule"  # rule | ml | llm | neural

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.fitted = False

    # ---- 训练（无可训练参数的检测器使用默认空实现）----
    def fit(self, train_rows: List[Dict[str, Any]], val_rows: List[Dict[str, Any]],
            cfg: Dict[str, Any]) -> "BaseDetector":
        self.fitted = True
        return self

    # ---- 打分 ----
    def score_text(self, text: str) -> Optional[float]:
        raise NotImplementedError

    def score_many(self, texts: List[str]) -> List[Optional[float]]:
        return [self.score_text(t) for t in texts]

    def predict(self, text: str, threshold: Optional[float] = None) -> Optional[int]:
        s = self.score_text(text)
        if s is None:
            return None
        return int(s >= (self.threshold if threshold is None else threshold))

    # ---- 持久化 ----
    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path | str) -> "BaseDetector":
        with Path(path).open("rb") as f:
            return pickle.load(f)
