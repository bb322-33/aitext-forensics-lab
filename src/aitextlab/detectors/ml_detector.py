"""监督学习检测器：

1. TfidfLRDetector —— 字符 n-gram + 分词词 n-gram 的 TF-IDF 逻辑回归。
   代表开源 AI 文本检测器中最常见的监督分类路线（神经检测器可理解为用
   预训练编码器替代 TF-IDF 特征）。
2. StyloRFDetector —— 人工语言学特征 + 随机森林，输出特征重要性，用于解释。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from ..features import FEATURE_COLUMNS, CharNgramLM, extract_style_features, tokenize_words
from .base import BaseDetector


class TfidfLRDetector(BaseDetector):
    name = "tfidf_lr"
    display_name = "TF-IDF n-gram + 逻辑回归"
    kind = "ml"

    def __init__(self, threshold: float = 0.5, max_features: int = 40000) -> None:
        super().__init__(threshold)
        self.max_features = max_features
        self.pipeline: Optional[Pipeline] = None

    def fit(self, train_rows, val_rows, cfg) -> "TfidfLRDetector":
        dcfg = cfg["detectors"]
        word_vec = TfidfVectorizer(
            tokenizer=tokenize_words,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=2,
            max_features=dcfg["tfidf_max_features"] // 2,
            sublinear_tf=True,
        )
        char_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            min_df=2,
            max_features=dcfg["tfidf_max_features"] // 2,
            sublinear_tf=True,
        )
        union = FeatureUnion([("word", word_vec), ("char", char_vec)])
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        self.pipeline = Pipeline([("features", union), ("clf", clf)])
        X = [r["text"] for r in train_rows]
        y = [1 if r["label"] == "ai" else 0 for r in train_rows]
        self.pipeline.fit(X, y)

        # 在验证集上按目标 FPR 校准阈值
        target_fpr = dcfg["calibrate_fpr"]
        val_human = [r["text"] for r in val_rows if r["label"] == "human"]
        if val_human:
            hs = self.pipeline.predict_proba(val_human)[:, 1]
            self.threshold = float(np.quantile(hs, 1.0 - target_fpr))
        self.fitted = True
        return self

    def score_text(self, text: str) -> float:
        if self.pipeline is None:
            raise RuntimeError("TfidfLRDetector 尚未 fit")
        return float(self.pipeline.predict_proba([text or ""])[0, 1])

    def score_many(self, texts: List[str]) -> List[float]:
        if self.pipeline is None:
            raise RuntimeError("TfidfLRDetector 尚未 fit")
        return self.pipeline.predict_proba([t or "" for t in texts])[:, 1].tolist()


class StyloRFDetector(BaseDetector):
    name = "stylo_rf"
    display_name = "风格特征 + 随机森林"
    kind = "ml"

    def __init__(self, threshold: float = 0.5, n_trees: int = 400) -> None:
        super().__init__(threshold)
        self.n_trees = n_trees
        self.lm: Optional[CharNgramLM] = None
        self.model: Optional[RandomForestClassifier] = None
        self.importances_: Optional[pd.DataFrame] = None

    def _build_X(self, texts: List[str]) -> pd.DataFrame:
        rows = [extract_style_features(t, lm=self.lm) for t in texts]
        return pd.DataFrame(rows)[FEATURE_COLUMNS]

    def fit(self, train_rows, val_rows, cfg) -> "StyloRFDetector":
        # 字符 n-gram LM 只在人类训练文本上学习“人类行文分布”
        human_texts = [r["text"] for r in train_rows if r["label"] == "human"]
        self.lm = CharNgramLM().fit(human_texts)

        X = self._build_X([r["text"] for r in train_rows])
        y = np.array([1 if r["label"] == "ai" else 0 for r in train_rows])
        self.model = RandomForestClassifier(
            n_estimators=cfg["detectors"]["rf_trees"],
            class_weight="balanced",
            random_state=cfg["random_seed"],
            n_jobs=-1,
        )
        self.model.fit(X, y)
        self.importances_ = pd.DataFrame(
            {"feature": FEATURE_COLUMNS, "importance": self.model.feature_importances_}
        ).sort_values("importance", ascending=False)

        target_fpr = cfg["detectors"]["calibrate_fpr"]
        val_human = [r["text"] for r in val_rows if r["label"] == "human"]
        if val_human:
            hs = self.model.predict_proba(self._build_X(val_human))[:, 1]
            self.threshold = float(np.quantile(hs, 1.0 - target_fpr))
        self.fitted = True
        return self

    def score_text(self, text: str) -> float:
        if self.model is None:
            raise RuntimeError("StyloRFDetector 尚未 fit")
        x = self._build_X([text or ""])
        return float(self.model.predict_proba(x)[0, 1])

    def score_many(self, texts: List[str]) -> List[float]:
        if self.model is None:
            raise RuntimeError("StyloRFDetector 尚未 fit")
        X = self._build_X(texts)
        return self.model.predict_proba(X)[:, 1].tolist()
