"""“去 AI 味”规避变换库（仅用于检测器鲁棒性对照实验）。

包含五类实验臂：
- synonym       同义词/口语词替换（攻击词汇型 AI 特征）
- restructure   句式拆分合并 + 连接词替换（攻击句长/节奏特征）
- colloquial    口语化语气与插入语（攻击正式度/语气特征）
- typo          低频同音/近形误写（模拟人工匆忙编辑的噪声压力）
- llm_paraphrase 大模型“人性化改写”（最强语义保持型规避臂，走缓存 API）

伦理边界：本模块只服务于已登记的攻防对照实验，不提供隐形字符、同形字、
元数据清除等反取证能力，也不面向“把任意作业改成不可检测”的产品化用途。
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .io_utils import stable_hash
from .llm import CachedLLMClient
from .features import split_sentences

# ---------------------------------------------------------------------------
# 词库（可审计、可扩展；替换方向以“高频 AI 套话 -> 普通口语/书面表达”为主）
# ---------------------------------------------------------------------------

SYNONYM_LEXICON: Dict[str, Tuple[str, ...]] = {
    # AI 高频框架词
    "综上所述": ("总的来看", "归结起来", "概括来说"),
    "总而言之": ("总的来说", "一句话概括"),
    "值得注意的是": ("值得一提的是", "需要留意的是"),
    "需要指出的是": ("要说清楚的是", "得说明的是"),
    "与此同时": ("这时候", "同时"),
    "由此可见": ("从这里能看出", "可见"),
    "不难发现": ("很容易发现", "可以看出"),
    "显而易见": ("很明显", "明摆着"),
    "首先": ("一开始", "先说第一点"),
    "其次": ("其次呢", "接下来"),
    "再次": ("再然后", "还有一层"),
    "此外": ("另外", "除此之外"),
    "然而": ("不过", "可是"),
    "因此": ("所以", "因而"),
    "进而": ("进一步", "接着"),
    "从而": ("这样就", "于是"),
    "不仅如此": ("不光这样", "再说了"),
    "一方面": ("一头", "先说一面"),
    "另一方面": ("另一头", "换个角度"),
    "具体而言": ("具体说", "说得细一点"),
    "总的来说": ("大体上看", "整体看下来"),
    "在一定程度上": ("多多少少", "多少有些"),
    "至关重要": ("非常关键", "特别要紧"),
    "不可或缺": ("少不了", "缺一不可"),
    "具有重要意义": ("意义不小", "挺重要的"),
    "发挥着重要作用": ("起了很大作用", "帮了大忙"),
    "扮演着重要角色": ("地位挺关键", "扮演关键角色"),
    "赋能": ("帮助", "支持"),
    "助力": ("帮助", "助推"),
    "保驾护航": ("提供保障", "守住底线"),
    "添砖加瓦": ("出一份力", "贡献力量"),
    "注入新活力": ("带来新气息", "增添活力"),
    "蓬勃发展": ("发展得很快", "红红火火地发展"),
    "日新月异": ("变化特别快", "几天一个样"),
    "深入推进": ("扎实推进", "一步步推进"),
    "全面提升": ("整体提高", "全方位提升"),
    "持续优化": ("不断改进", "一直优化"),
    "显著提升": ("明显提高", "提升一大截"),
    "不断提升": ("慢慢提高", "一点点提升"),
    "广阔前景": ("很大的发展空间", "看好的前景"),
    "重要举措": ("重要做法", "关键一步"),
    "必然要求": ("必然需要", "免不了的要求"),
    "日新月异的发展": ("快速的变化", ""),
    # 常用书面词 -> 口语/普通表达
    "非常": ("特别", "十分"),
    "十分": ("特别", "相当"),
    "诸多": ("很多", "不少"),
    "较为": ("比较", "还算"),
    "日益": ("越来越", "一天天"),
    "逐渐": ("慢慢", "渐渐"),
    "诸如": ("比如", "像"),
    "倘若": ("要是", "如果"),
    "因此，": ("所以，",),
    "然而，": ("不过，", "可是，"),
    "此外，": ("另外，", "还有，"),
}

COLLOQUIAL_WORD_MAP: Dict[str, Tuple[str, ...]] = {
    "非常": ("挺", "特别"),
    "十分": ("挺"),
    "因此": ("所以",),
    "然而": ("不过",),
    "此外": ("另外",),
    "逐渐": ("慢慢",),
    "日益": ("越来越",),
    "诸多": ("很多",),
    "较为": ("比较",),
    "诸如": ("比如",),
    "是否": ("是不是",),
    "能否": ("能不能",),
    "予以": ("给予", "加以"),
    "无需": ("不用",),
    "而非": ("而不是",),
}

SENTENCE_INIT_FILLERS = ("其实", "说实话", "我觉得", "讲真", "怎么说呢", "反正", "在我看来")
SENTENCE_FINAL_PARTICLES = ("啊", "呢", "吧", "嘛", "呀")

# 常见同音/近形误写对（模拟人工快速输入的真实错误，非对抗性字符隐藏）
TYPO_MAP: Dict[str, Tuple[str, ...]] = {
    "的": ("地", "得"),
    "地": ("的",),
    "得": ("的",),
    "在": ("再",),
    "再": ("在",),
    "那": ("哪",),
    "哪": ("那",),
    "即": ("既",),
    "既": ("即",),
    "已": ("以",),
    "以": ("已",),
    "做": ("作",),
    "作": ("做",),
    "像": ("象",),
    "象": ("像",),
}

MARKER_REPLACEMENTS: Dict[str, Tuple[str, ...]] = {
    "首先": ("一开始", "起先"),
    "其次": ("还有", "接下来"),
    "再次": ("再然后", "另外一层"),
    "最后": ("到最后", "末了"),
    "此外": ("另外", "还有"),
    "然而": ("不过", "可是"),
    "因此": ("所以", "于是"),
    "综上": ("总的看", "归结起来"),
    "综上所述": ("总的来看", "概括起来"),
    "值得注意的是": ("要注意的是", "值得一提的是"),
}


@dataclass
class AttackResult:
    condition: str
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)


def rng_for(seed: int, sample_id: str, condition: str) -> random.Random:
    h = stable_hash(seed, sample_id, condition)
    return random.Random(int(h, 16))


def _span_replace(text: str, lexicon: Dict[str, Tuple[str, ...]], rng: random.Random,
                  apply_prob: float) -> Tuple[str, List[List[str]]]:
    """最长匹配单次扫描，按概率替换命中的词；返回新文本与替换记录。"""
    keys = sorted(lexicon.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(k) for k in keys))
    records: List[List[str]] = []

    def _cb(m: re.Match) -> str:
        key = m.group(0)
        if rng.random() >= apply_prob:
            return key
        alts = [a for a in lexicon[key] if a]
        if not alts:
            return key
        new = rng.choice(alts)
        records.append([key, new])
        return new

    return pattern.sub(_cb, text), records


# ---------------------------------------------------------------------------
# 各攻击臂
# ---------------------------------------------------------------------------

def synonym_attack(text: str, rng: random.Random, rate: float) -> AttackResult:
    new_text, records = _span_replace(text, SYNONYM_LEXICON, rng, rate)
    return AttackResult("synonym", new_text, {
        "n_replacements": len(records),
        "replacements": records[:60],
        "rate": rate,
    })


def colloquial_attack(text: str, rng: random.Random, sentence_rate: float) -> AttackResult:
    # 1) 词汇口语化
    new_text, word_records = _span_replace(text, COLLOQUIAL_WORD_MAP, rng, 0.55)

    # 2) 句子层面加入语气词/口头禅
    sents = split_sentences(new_text)
    n_changed = 0
    if sents:
        idxs = [i for i, s in enumerate(sents) if len(s) >= 8]
        k = max(1, int(len(idxs) * sentence_rate)) if idxs else 0
        chosen = set(rng.sample(idxs, min(k, len(idxs))))
        for i in chosen:
            s = sents[i]
            body, tail = s, ""
            if s and s[-1] in "。！？!?":
                body, tail = s[:-1], s[-1]
            if not body:
                continue
            if rng.random() < 0.5 and len(body) >= 12:
                filler = rng.choice(SENTENCE_INIT_FILLERS)
                body = f"{filler}，{body[0].lower() + body[1:]}" if body[0].isascii() and body[0].isalpha() else f"{filler}，{body}"
            if tail in ("。", "", "！", "!") and body[-1] not in "呢吧嘛啊呀":
                body = body + rng.choice(SENTENCE_FINAL_PARTICLES)
            sents[i] = body + (tail or "。")
            n_changed += 1
        new_text = "".join(sents)

    return AttackResult("colloquial", new_text, {
        "n_word_replacements": len(word_records),
        "word_replacements": word_records[:40],
        "n_sentences_changed": n_changed,
        "sentence_rate": sentence_rate,
    })


def restructure_attack(text: str, rng: random.Random, max_splits: int = 4) -> AttackResult:
    sents = split_sentences(text)
    actions: List[str] = []

    # 1) 把过长、逗号过多的句子从中间逗号处拆成两句
    splittable = [i for i, s in enumerate(sents)
                  if len(s) >= 45 and s.count("，") >= 2]
    rng.shuffle(splittable)
    split_budget = min(max_splits, len(splittable))
    for i in splittable[:split_budget]:
        s = sents[i]
        comma_pos = [m.start() for m in re.finditer("，", s)]
        if len(comma_pos) < 2:
            continue
        mid = comma_pos[len(comma_pos) // 2]
        sents[i] = s[:mid] + "。" + s[mid + 1:]
        actions.append("split_long_sentence")

    # 2) 合并相邻的短句（最多 2 处）
    merge_budget = 2
    i = 0
    while i < len(sents) - 1 and merge_budget > 0:
        a, b = sents[i], sents[i + 1]
        if len(a) <= 16 and len(b) <= 16 and a.endswith("。"):
            sents[i] = a[:-1] + "，" + b
            del sents[i + 1]
            actions.append("merge_short_sentences")
            merge_budget -= 1
        i += 1

    new_text = "".join(sents)

    # 3) 替换句首/句中框架连接词
    new_text, marker_records = _span_replace(new_text, MARKER_REPLACEMENTS, rng, 0.7)
    return AttackResult("restructure", new_text, {
        "actions": actions,
        "n_marker_replacements": len(marker_records),
        "marker_replacements": marker_records[:40],
    })


def typo_attack(text: str, rng: random.Random, char_rate: float) -> AttackResult:
    chars = list(text)
    eligible = [i for i, c in enumerate(chars) if c in TYPO_MAP]
    k = int(len(chars) * char_rate)
    chosen = set(rng.sample(eligible, min(k, len(eligible))))
    records: List[List[str]] = []
    for i in chosen:
        old = chars[i]
        new = rng.choice(TYPO_MAP[old])
        chars[i] = new
        records.append([old, new])
    return AttackResult("typo", "".join(chars), {
        "n_typos": len(records),
        "typos": records[:80],
        "char_rate": char_rate,
    })


LLM_PARAPHRASE_SYSTEM = (
    "你是一名中文写作编辑，正在做检测器鲁棒性教学实验。"
    "请在不改变原文事实、数字、专有名词、立场和关键结论的前提下改写用户文本，要求："
    "1) 长短句结合，打破整齐的排比和“首先/其次/最后”模板；"
    "2) 减少空泛套话，换成具体、自然、略带口语感的表达；"
    "3) 允许调整语序、合并或拆分句子，但保持段落完整；"
    "4) 只输出改写后的正文，不要解释、不要标题、不要 Markdown。"
)


def llm_paraphrase_attack(text: str, client: CachedLLMClient,
                          temperature: float = 0.9, max_tokens: int = 1400) -> AttackResult:
    content = client.chat(
        [
            {"role": "system", "content": LLM_PARAPHRASE_SYSTEM},
            {"role": "user", "content": text},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        tag="llm_paraphrase",
    )
    content = content.strip().strip("“”\"'")
    return AttackResult("llm_paraphrase", content, {"model": client.model})


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------

DETERMINISTIC_CONDITIONS = ("synonym", "restructure", "colloquial", "typo")


def make_variant(text: str, condition: str, sample_id: str, seed: int,
                 cfg: Dict[str, Any], client: Optional[CachedLLMClient] = None) -> AttackResult:
    rng = rng_for(seed, sample_id, condition)
    acfg = cfg["attacks"]
    if condition == "original":
        return AttackResult("original", text, {})
    if condition == "synonym":
        return synonym_attack(text, rng, acfg["synonym_rate"])
    if condition == "restructure":
        return restructure_attack(text, rng, acfg["restructure_max_splits"])
    if condition == "colloquial":
        return colloquial_attack(text, rng, acfg["colloquial_sentence_rate"])
    if condition == "typo":
        return typo_attack(text, rng, acfg["typo_char_rate"])
    if condition == "llm_paraphrase":
        if client is None:
            raise RuntimeError("llm_paraphrase 需要 CachedLLMClient")
        return llm_paraphrase_attack(
            text, client,
            temperature=cfg["llm"]["temperature_gen"],
            max_tokens=cfg["llm"]["max_tokens"],
        )
    raise ValueError(f"未知实验条件: {condition}")
