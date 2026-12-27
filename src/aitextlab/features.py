"""中文写作风格特征工程 + 透明规则评分 + 字符 n-gram 语言模型。

设计原则：
1. 全部特征可解释、可复现，不依赖外部模型下载；
2. 同一组特征同时服务于规则检测器、随机森林、可视化与辅助工具；
3. 特征只描述统计风格，不单独作为“作弊”证据。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import jieba

# 关闭 jieba 初始化日志
jieba.initialize()
jieba.setLogLevel(60)

# ---------------------------------------------------------------------------
# 文本切分
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?；;…])\s*|\n+")
_PUNCT_RE = re.compile(r"[，。！？；：、“”‘’\"'（）()《》〈〉【】\[\]…—\-,.!?;:~·\s]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def split_sentences(text: str) -> List[str]:
    """按句末标点与换行切分中文句子，保留非空句子。"""
    if not text:
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text)]
    sents: List[str] = []
    for p in parts:
        if not p:
            continue
        # 过长且完全没有句末标点的片段按逗号再切一次，避免超长句主导统计
        if len(p) > 80 and ("，" in p or "," in p):
            sub = re.split(r"(?<=[，,])", p)
            buf = ""
            for seg in sub:
                buf += seg
                if len(buf) >= 35:
                    sents.append(buf.strip())
                    buf = ""
            if buf.strip():
                sents.append(buf.strip())
        else:
            sents.append(p)
    return [s for s in sents if s]


def split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n{1,}|　{2,}", text or "") if p.strip()]


def tokenize_words(text: str) -> List[str]:
    return [w.strip() for w in jieba.lcut(text or "") if w.strip() and not _PUNCT_RE.fullmatch(w.strip())]


# ---------------------------------------------------------------------------
# “AI 味”词表（教学用可解释词表，可在 config 外审计）
# ---------------------------------------------------------------------------

AI_PHRASES: Tuple[str, ...] = (
    "首先", "其次", "再次", "最后", "总之", "综上所述", "综上", "总的来说", "总而言之",
    "值得注意的是", "需要指出的是", "不得不提", "不难发现", "由此可见", "显而易见",
    "与此同时", "在此背景下", "在当今社会", "当今时代", "随着科技的发展", "随着社会的发展",
    "在这一过程中", "在一定程度上", "在很大程度上", "扮演着重要角色", "发挥着重要作用",
    "具有重要意义", "意义重大", "至关重要", "不可或缺", "举足轻重", "深远影响", "积极影响",
    "负面影响", "不仅如此", "一方面", "另一方面", "赋能", "助力", "保驾护航", "添砖加瓦",
    "注入新活力", "注入强大动力", "新篇章", "新征程", "高质量发展", "持续优化", "深入推进",
    "全面提升", "有效提升", "显著提升", "不断提升", "进一步推动", "蓬勃发展", "日新月异",
    "涌现出", "机遇与挑战并存", "双刃剑", "提供了有力支撑", "奠定坚实基础", "创造良好条件",
    "广阔前景", "重要举措", "必然要求", "内在需求", "具体而言", "一般来说", "从本质上看",
    "本质上", "核心在于", "关键在于", "归根结底", "让我们一起", "共同迎接", "迎接更加",
    "书写", "华丽篇章", "深刻变革", "前所未有", "方兴未艾", "如火如荼", "深入人心",
)

# 正则型套路（允许中间有少量插入成分）
AI_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"随着[^。；，]{0,18}的(?:发展|进步|普及|深入)"),
    re.compile(r"在[^。；，]{0,16}的过程中"),
    re.compile(r"不仅[^。；，]{0,20}而且"),
    re.compile(r"既[^。；，]{0,16}又[^。；，]{0,16}"),
    re.compile(r"为[^。；，]{0,18}提供了[^。；，]{0,12}(?:支持|保障|基础|动力)"),
)

# 框架连接词（计入连接密度）
CONNECTORS: Tuple[str, ...] = (
    "首先", "其次", "然后", "再次", "最后", "此外", "另外", "同时", "然而", "但是",
    "不过", "因此", "所以", "于是", "综上", "总之", "并且", "而且", "进而", "从而",
    "一方面", "另一方面", "尽管如此", "由此可见", "具体而言",
)

COLLOQUIAL_PARTICLES = set("的了呢吧啊嘛呀哦呗啥哈嘛哎喔哇")
FIRST_PERSON = ("我", "我们", "咱", "咱们", "笔者")

# ---------------------------------------------------------------------------
# 统计工具
# ---------------------------------------------------------------------------


def _mean_std(xs: Sequence[float]) -> Tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    m = sum(xs) / len(xs)
    var = sum((x - m) ** 2 for x in xs) / len(xs)
    return m, math.sqrt(var)


def _cv(xs: Sequence[float]) -> float:
    m, sd = _mean_std(xs)
    return sd / m if m > 1e-9 else 0.0


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# 特征提取
# ---------------------------------------------------------------------------

FEATURE_COLUMNS: List[str] = [
    "n_chars", "n_sentences", "n_words",
    "sent_len_mean", "sent_len_std", "sent_len_cv",
    "sent_char_mean", "sent_char_std", "sent_char_cv",
    "short_sent_ratio", "long_sent_ratio",
    "word_len_mean", "ttr",
    "punct_per_100", "comma_period_ratio",
    "ai_phrase_count", "ai_phrase_per_100", "ai_pattern_count",
    "connector_per_100",
    "first_person_per_100", "particle_per_100",
    "digit_per_100", "latin_per_100",
    "para_count", "para_len_cv",
    "char_lm_surprisal",
]


@dataclass
class StyleAnalysis:
    features: Dict[str, float]
    ai_phrase_hits: List[str] = field(default_factory=list)
    sentences: List[str] = field(default_factory=list)
    words: List[str] = field(default_factory=list)
    rule_score: float = 0.0
    rule_reasons: List[Tuple[str, float, str]] = field(default_factory=list)


def extract_style_features(text: str, lm: Optional["CharNgramLM"] = None) -> Dict[str, float]:
    """提取有序数值特征字典。text 为空或极短时返回全 0 特征。"""
    text = text or ""
    sents = split_sentences(text)
    words = tokenize_words(text)
    paras = split_paragraphs(text)

    n_chars = len(_CJK_RE.findall(text))
    n_sent = len(sents)
    n_words = len(words)

    sent_word_lens = [len(tokenize_words(s)) for s in sents]
    sent_char_lens = [len(_CJK_RE.findall(s)) for s in sents]
    sw_mean, sw_std = _mean_std(sent_word_lens)
    sc_mean, sc_std = _mean_std(sent_char_lens)

    short_ratio = sum(1 for x in sent_char_lens if x <= 12) / n_sent if n_sent else 0.0
    long_ratio = sum(1 for x in sent_char_lens if x >= 45) / n_sent if n_sent else 0.0

    word_lens = [len(w) for w in words]
    wl_mean, _ = _mean_std(word_lens)
    ttr = (len(set(words)) / n_words) if n_words else 0.0

    n_punct = len(_PUNCT_RE.findall(text))
    punct_per_100 = 100.0 * n_punct / n_chars if n_chars else 0.0
    n_comma = len(re.findall(r"[，,]", text))
    n_period = len(re.findall(r"[。！？!?]", text))
    comma_period_ratio = n_comma / n_period if n_period else float(n_comma)

    phrase_hits: List[str] = []
    for p in AI_PHRASES:
        c = text.count(p)
        if c:
            phrase_hits.extend([p] * c)
    pattern_count = sum(len(p.findall(text)) for p in AI_PATTERNS)
    n_phrase = len(phrase_hits) + pattern_count
    phrase_per_100 = 100.0 * n_phrase / n_chars if n_chars else 0.0

    n_conn = sum(text.count(c) for c in CONNECTORS)
    connector_per_100 = 100.0 * n_conn / n_chars if n_chars else 0.0

    n_first = sum(text.count(p) for p in FIRST_PERSON)
    first_per_100 = 100.0 * n_first / n_chars if n_chars else 0.0

    n_particle = sum(text.count(p) for p in COLLOQUIAL_PARTICLES)
    particle_per_100 = 100.0 * n_particle / n_chars if n_chars else 0.0

    n_digit = len(re.findall(r"\d", text))
    n_latin = len(re.findall(r"[A-Za-z]", text))
    digit_per_100 = 100.0 * n_digit / len(text) if text else 0.0
    latin_per_100 = 100.0 * n_latin / len(text) if text else 0.0

    para_lens = [len(p) for p in paras]
    para_cv = _cv(para_lens)

    surprisal = lm.mean_surprisal(text) if lm is not None else 0.0

    feats: Dict[str, float] = {
        "n_chars": float(n_chars),
        "n_sentences": float(n_sent),
        "n_words": float(n_words),
        "sent_len_mean": sw_mean,
        "sent_len_std": sw_std,
        "sent_len_cv": _cv(sent_word_lens),
        "sent_char_mean": sc_mean,
        "sent_char_std": sc_std,
        "sent_char_cv": _cv(sent_char_lens),
        "short_sent_ratio": short_ratio,
        "long_sent_ratio": long_ratio,
        "word_len_mean": wl_mean,
        "ttr": ttr,
        "punct_per_100": punct_per_100,
        "comma_period_ratio": comma_period_ratio,
        "ai_phrase_count": float(n_phrase),
        "ai_phrase_per_100": phrase_per_100,
        "ai_pattern_count": float(pattern_count),
        "connector_per_100": connector_per_100,
        "first_person_per_100": first_per_100,
        "particle_per_100": particle_per_100,
        "digit_per_100": digit_per_100,
        "latin_per_100": latin_per_100,
        "para_count": float(len(paras)),
        "para_len_cv": para_cv,
        "char_lm_surprisal": surprisal,
    }
    return feats


# ---------------------------------------------------------------------------
# 透明规则评分（教学基线，权重公开，阈值在验证集上按 FPR 校准）
# ---------------------------------------------------------------------------

RULE_WEIGHTS: Dict[str, float] = {
    "phrase": 0.26,
    "burstiness": 0.22,
    "comma_splice": 0.10,
    "ttr": 0.10,
    "connector": 0.14,
    "paragraph_uniform": 0.08,
    "particle_absence": 0.10,
}


def rule_ai_score(feats: Dict[str, float]) -> Tuple[float, List[Tuple[str, float, str]]]:
    """返回 0~1 的 AI 风格规则分与可读理由 [(组件, 组件分, 说明)]。"""
    components: List[Tuple[str, float, str]] = []

    phrase_c = _clamp(feats["ai_phrase_per_100"] / 2.5)
    components.append(("phrase", phrase_c, f"AI 套话密度 {feats['ai_phrase_per_100']:.2f} 次/百字"))

    burst_c = _clamp((0.55 - feats["sent_len_cv"]) / 0.55)
    components.append(("burstiness", burst_c, f"句长变异系数 {feats['sent_len_cv']:.2f}（越低越整齐）"))

    comma_c = _clamp((feats["comma_period_ratio"] - 1.5) / 4.0)
    components.append(("comma_splice", comma_c, f"逗号/句号比 {feats['comma_period_ratio']:.2f}"))

    ttr_c = _clamp((0.55 - feats["ttr"]) / 0.35)
    components.append(("ttr", ttr_c, f"类符形符比 {feats['ttr']:.2f}（越低用词越重复）"))

    conn_c = _clamp(feats["connector_per_100"] / 6.0)
    components.append(("connector", conn_c, f"框架连接词密度 {feats['connector_per_100']:.2f} 次/百字"))

    para_c = _clamp((0.7 - feats["para_len_cv"]) / 0.7)
    components.append(("paragraph_uniform", para_c, f"段落长度变异 {feats['para_len_cv']:.2f}"))

    particle_c = _clamp((6.0 - feats["particle_per_100"]) / 6.0)
    components.append(("particle_absence", particle_c, f"口语语气词密度 {feats['particle_per_100']:.2f} 次/百字"))

    score = sum(RULE_WEIGHTS[k] * c for k, c, _ in components)
    return _clamp(score), components


def analyze_text(text: str, lm: Optional["CharNgramLM"] = None) -> StyleAnalysis:
    feats = extract_style_features(text, lm=lm)
    score, reasons = rule_ai_score(feats)
    hits: List[str] = []
    for p in AI_PHRASES:
        if p in (text or ""):
            hits.append(p)
    return StyleAnalysis(
        features=feats,
        ai_phrase_hits=sorted(set(hits)),
        sentences=split_sentences(text),
        words=tokenize_words(text),
        rule_score=score,
        rule_reasons=reasons,
    )


# ---------------------------------------------------------------------------
# 字符级三元插值语言模型（在人类语料上训练，作为困惑度/意外度特征）
# ---------------------------------------------------------------------------


class CharNgramLM:
    """字符级 unigram/bigram/trigram 插值 + Add-k 平滑。

    这是教学版统计语言模型，用来演示“基于困惑度/意外度”的检测器原理，
    不是神经大模型；它在小样本中文语料上即可快速训练。
    """

    def __init__(self, alpha: float = 0.01,
                 lambdas: Tuple[float, float, float] = (0.10, 0.30, 0.60)) -> None:
        self.alpha = alpha
        self.l1, self.l2, self.l3 = lambdas
        self.uni: Counter = Counter()
        self.bi: Counter = Counter()
        self.tri: Counter = Counter()
        self.n_chars = 0
        self.vocab_size = 0

    def fit(self, texts: Sequence[str]) -> "CharNgramLM":
        for text in texts:
            chars = [c for c in (text or "") if not c.isspace()]
            self.n_chars += len(chars)
            self.uni.update(chars)
            self.bi.update(zip(chars[:-1], chars[1:]))
            self.tri.update(zip(chars[:-2], chars[1:-1], chars[2:]))
        self.vocab_size = max(len(self.uni), 1)
        return self

    def _prob(self, c: str, prev2: str, prev1: str) -> float:
        v = self.vocab_size
        a = self.alpha
        p1 = (self.uni.get(c, 0) + a) / (self.n_chars + a * v)
        p2 = (self.bi.get((prev1, c), 0) + a) / (self.uni.get(prev1, 0) + a * v)
        p3 = (self.tri.get((prev2, prev1, c), 0) + a) / (self.bi.get((prev2, prev1), 0) + a * v)
        return self.l1 * p1 + self.l2 * p2 + self.l3 * p3

    def mean_surprisal(self, text: str) -> float:
        chars = [c for c in (text or "") if not c.isspace()]
        if len(chars) < 3 or self.n_chars == 0:
            return 0.0
        total = 0.0
        for i in range(2, len(chars)):
            p = self._prob(chars[i], chars[i - 2], chars[i - 1])
            total -= math.log2(max(p, 1e-12))
        return total / (len(chars) - 2)

    def perplexity(self, text: str) -> float:
        return 2.0 ** self.mean_surprisal(text)
