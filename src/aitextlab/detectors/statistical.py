"""透明规则检测器：可解释风格加权分 + 验证集 FPR 阈值校准。

对应开源检测器调研中的“统计/风格启发式”路线（如困惑度、突发度、
模板词密度等人工特征的加权组合），优点是完全可审计，缺点是易被针对性改写绕过。
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..features import rule_ai_score, extract_style_features
from .base import BaseDetector


class RuleDetector(BaseDetector):
    name = "rule_rubric"
    display_name = "规则风格检测器（可解释加权）"
    kind = "rule"

    def fit(self, train_rows, val_rows, cfg) -> "RuleDetector":
        target_fpr = cfg["detectors"]["calibrate_fpr"]
        human_scores = [
            rule_ai_score(extract_style_features(r["text"]))[0]
            for r in val_rows if r["label"] == "human"
        ]
        if human_scores:
            # 取人类验证集分数的 (1-target_fpr) 分位作为阈值，使验证集 FPR≈target_fpr
            self.threshold = float(np.quantile(human_scores, 1.0 - target_fpr))
        else:
            self.threshold = 0.5
        self.fitted = True
        return self

    def score_text(self, text: str) -> float:
        score, _ = rule_ai_score(extract_style_features(text or ""))
        return float(score)

    def explain(self, text: str):
        feats = extract_style_features(text or "")
        score, reasons = rule_ai_score(feats)
        return score, reasons, feats
