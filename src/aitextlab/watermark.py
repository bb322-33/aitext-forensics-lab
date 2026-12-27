"""KGW 风格绿名单统计水印：检测器实现 + 编辑攻击下的功效衰减模拟。

原理（Kirchenbauer et al., 2023, arXiv:2301.10226）：
- 对每个上下文（前一个 token），用密钥+上下文哈希把候选词表确定性切成
  绿名单 G（比例 gamma）与红名单；
- 水印生成时提高绿名单 token 的采样概率（偏置 delta）；
- 检测时对给定文本逐位置判断“当前 token 是否落在由前一 token 派生的绿名单”，
  绿名单计数 G 在无水印零假设下服从 Binomial(T, gamma)，使用
  z = (G - gamma*T) / sqrt(gamma*(1-gamma)*T) 做显著性检验。

本模块实现教学复现版：
1. 抽象 token 流上的蒙特卡洛功效实验（始终可运行）；
2. 对任意中文文本按字符码位构造同方案探测器探针，展示“方案对齐”前提。

边界声明：只在自造模拟流上验证水印鲁棒性边界，不包含任何针对真实部署
水印（平台内容标识、C2PA、隐式溯源水印等）的移除、破解或规避功能。
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, List, Sequence, Tuple


def is_green(prev_token: int, current_token: int, gamma: float, key: str) -> bool:
    """当前 token 是否属于由 (密钥, 前一 token) 派生的绿名单。"""
    digest = hashlib.sha256(
        f"{key}|{prev_token}|{current_token}".encode("utf-8")
    ).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    return u < gamma


def watermark_z(tokens: Sequence[int], gamma: float, key: str,
                vocab_size: int | None = None) -> Tuple[float, int, int]:
    """对 token 流计算 KGW z 统计量。返回 (z, 绿名单数, 有效位置数)。"""
    if len(tokens) < 2:
        return 0.0, 0, 0
    green = 0
    total = 0
    for i in range(1, len(tokens)):
        if is_green(tokens[i - 1], tokens[i], gamma, key):
            green += 1
        total += 1
    expected = gamma * total
    denom = math.sqrt(gamma * (1.0 - gamma) * total)
    z = (green - expected) / denom if denom > 0 else 0.0
    return z, green, total


def _sample_green(rng: random.Random, prev: int, vocab_size: int,
                  gamma: float, key: str, want_green: bool, max_tries: int = 64) -> int:
    for _ in range(max_tries):
        cand = rng.randrange(vocab_size)
        if is_green(prev, cand, gamma, key) == want_green:
            return cand
    return rng.randrange(vocab_size)


def sample_stream(rng: random.Random, length: int, vocab_size: int,
                  gamma: float, delta: float, key: str, watermarked: bool) -> List[int]:
    """生成模拟 token 流。

    零假设：每个当前 token 在词表上均匀采样，绿名单比例期望 gamma。
    水印流：在 logits 上给绿名单加 delta 偏置（KGW 原始设定常用 delta=2.0），
    等价于绿/红赔率乘 e^delta，绿名单边际概率
    p = gamma*e^delta / (gamma*e^delta + (1-gamma))。
    """
    tokens = [rng.randrange(vocab_size)]
    if watermarked:
        odds = math.exp(delta)
        p_green = (gamma * odds) / (gamma * odds + (1.0 - gamma))
    else:
        p_green = gamma
    for _ in range(length - 1):
        prev = tokens[-1]
        want_green = rng.random() < p_green
        tokens.append(_sample_green(rng, prev, vocab_size, gamma, key, want_green))
    return tokens


def apply_token_edits(tokens: Sequence[int], rng: random.Random, edit_rate: float,
                      vocab_size: int) -> List[int]:
    """模拟 paraphrase 造成的 token 删除/替换/插入（三类各占 edit_rate/3）。"""
    out: List[int] = []
    third = edit_rate / 3.0
    for tok in tokens:
        u = rng.random()
        if u < third:
            continue  # 删除
        if u < 2 * third:
            out.append(rng.randrange(vocab_size))  # 替换
            continue
        out.append(tok)
        if u < edit_rate:
            out.append(rng.randrange(vocab_size))  # 插入
    return out


def run_power_experiment(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """长度 × 编辑率 × 有水印/零假设 的蒙特卡洛实验，返回长表记录。"""
    wcfg = cfg["watermark"]
    seed = cfg["random_seed"]
    vocab = wcfg["vocab_size"]
    gamma = wcfg["gamma"]
    delta = wcfg["delta"]
    z_thr = wcfg["z_threshold"]
    n_trials = wcfg["n_trials"]
    key = wcfg["key"]

    rows: List[Dict[str, Any]] = []
    for length in wcfg["lengths"]:
        for edit_rate in wcfg["edit_rates"]:
            for watermarked in (False, True):
                zs: List[float] = []
                detect = 0
                for t in range(n_trials):
                    rng = random.Random(
                        seed + t * 7919 + length * 31 + int(edit_rate * 1000)
                        + (1 if watermarked else 0)
                    )
                    stream = sample_stream(rng, length, vocab, gamma, delta, key, watermarked)
                    if edit_rate > 0:
                        stream = apply_token_edits(stream, rng, edit_rate, vocab)
                    z, _, T = watermark_z(stream, gamma, key, vocab)
                    zs.append(z)
                    if z >= z_thr:
                        detect += 1
                rows.append({
                    "length": length,
                    "edit_rate": edit_rate,
                    "condition": "watermarked" if watermarked else "null",
                    "n_trials": n_trials,
                    "mean_z": round(sum(zs) / len(zs), 4),
                    "detect_rate": round(detect / n_trials, 4),
                    "z_threshold": z_thr,
                    "gamma": gamma,
                    "delta": delta,
                })
    return rows


def text_watermark_probe(text: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """对真实文本按 Unicode 码位做 KGW 同方案探针。

    只有生成端使用同一 key/gamma/分词方案嵌入水印时，z 统计才有检出意义；
    对普通文本预期 z 近似标准正态。“未检出”不能作为“无 AI 参与”的证据。
    """
    wcfg = cfg["watermark"]
    gamma = wcfg["gamma"]
    key = wcfg["key"]
    tokens = [ord(c) for c in (text or "") if not c.isspace()]
    z, green, total = watermark_z(tokens, gamma, key, wcfg["vocab_size"])
    return {
        "z": round(z, 4),
        "green": green,
        "tokens": total,
        "gamma": gamma,
        "detected_at_z4": bool(z >= wcfg["z_threshold"]),
        "scheme_aligned": False,
    }
