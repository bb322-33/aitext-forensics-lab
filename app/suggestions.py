"""“去 AI 味”辅助工具的写作改进建议引擎。

定位：写作质量辅助与透明度教育，而不是“一键绕过检测器”。
建议聚焦于具体性、节奏、个人声音与事实核查；工具不提供以规避检测为
唯一目标的自动改写，也不输出“保证检测不出来”之类承诺。
"""
from __future__ import annotations

from typing import Any, Dict, List

from aitextlab.features import StyleAnalysis


def build_suggestions(a: StyleAnalysis) -> List[Dict[str, str]]:
    f = a.features
    tips: List[Dict[str, str]] = []

    if a.ai_phrase_hits:
        hits = "、".join(a.ai_phrase_hits[:10])
        tips.append({
            "level": "高",
            "title": "删除或落实空泛套话",
            "detail": f"检测到高频模板表达：{hits}。这类表达不携带具体信息，"
                      "建议直接删除，或替换为可核查的事实、数字、场景与个人观察。",
        })

    if f["sent_len_cv"] < 0.28 and f["n_sentences"] >= 4:
        tips.append({
            "level": "中",
            "title": "打破整齐的句长节奏",
            "detail": f"句长变异系数仅 {f['sent_len_cv']:.2f}，句子长度过于接近。"
                      "可把长句拆成短句，或用一个有细节的短句强调重点，形成自然的长短交错。",
        })

    if f["comma_period_ratio"] > 3.0:
        tips.append({
            "level": "中",
            "title": "减少“一逗到底”",
            "detail": f"逗号/句号比为 {f['comma_period_ratio']:.2f}，存在较多逗号拼接长句。"
                      "建议在语义完整处改用句号、分号或拆分为两个句子。",
        })

    if f["connector_per_100"] > 3.0:
        tips.append({
            "level": "中",
            "title": "减少显性论证脚手架",
            "detail": f"框架连接词密度 {f['connector_per_100']:.2f} 次/百字。"
                      "“首先/其次/最后”等连接词过密会显得模板化，"
                      "可让段落之间靠逻辑与设问自然衔接，只在真正需要处保留。",
        })

    if f["ttr"] < 0.42 and f["n_words"] >= 60:
        tips.append({
            "level": "低",
            "title": "降低用词重复",
            "detail": f"类符形符比 {f['ttr']:.2f} 偏低，部分词语重复较多。"
                      "可替换重复的动词/形容词，或补充更精确的术语与具体名称。",
        })

    if f["first_person_per_100"] < 0.4 and f["n_chars"] >= 200:
        tips.append({
            "level": "低",
            "title": "加入可验证的个人视角",
            "detail": "文本缺少第一人称经验与具体场景。可加入你自己的经历、"
                      "观察时间地点、对话或操作细节——这些内容同时能在面谈复核中说明来源。",
        })

    if not tips:
        tips.append({
            "level": "提示",
            "title": "统计特征较自然",
            "detail": "当前文本的统计节奏没有明显模板化特征。请注意：这不能证明作者身份，"
                      "检测器也可能漏报；请保留写作过程材料并遵守课程的 AI 使用声明要求。",
        })

    tips.append({
        "level": "合规",
        "title": "学术诚信与透明声明",
        "detail": "本工具只提供写作改进建议，不承诺、也不帮助“规避检测”。"
                  "若写作中使用了生成式 AI，请按课程要求如实声明使用范围；"
                  "不得将本工具用于作业代写、伪造原创过程或消除版权溯源信息。",
    })
    return tips


def decision_support(scores: Dict[str, float], thresholds: Dict[str, float],
                     rule_score: float) -> Dict[str, Any]:
    """教师端决策支持：只给“建议复核层级”，绝不自动认定作弊。

    scores: {detector_name: score P(AI)}；thresholds: {detector_name: threshold}
    """
    flagged = [name for name, s in scores.items()
               if s is not None and name in thresholds and s >= thresholds[name]]
    n = len(scores)
    if len(flagged) >= 2:
        tier = "orange"
        label = "橙色：多信号一致，建议人工深度复核 + 面谈核实"
    elif len(flagged) == 1 or rule_score >= 0.62:
        tier = "yellow"
        label = "黄色：存在可疑信号，建议人工复核并补充过程性材料"
    else:
        tier = "green"
        label = "绿色：当前统计信号较弱，按常规作业流程处理"
    return {
        "tier": tier, "label": label, "flagged_detectors": flagged,
        "n_detectors": n,
        "disclaimer": "该分层仅为研判排序的辅助提示，不是作弊认定结论；"
                      "必须结合过程性证据、文本内证据与学生申辩，按学校程序处理。",
    }
