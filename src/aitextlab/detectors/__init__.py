"""检测器族：规则基线 / TF-IDF+LR / 风格随机森林 / LLM 评审 / 开源 RoBERTa 适配器。"""
from .base import BaseDetector
from .statistical import RuleDetector
from .ml_detector import TfidfLRDetector, StyloRFDetector
from .llm_judge import LLMJudgeDetector
from .hf_roberta import HFRobertaDetector

__all__ = [
    "BaseDetector",
    "RuleDetector",
    "TfidfLRDetector",
    "StyloRFDetector",
    "LLMJudgeDetector",
    "HFRobertaDetector",
]
