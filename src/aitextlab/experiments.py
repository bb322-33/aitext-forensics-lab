"""对照实验编排与统计分析：

- 生成 样本 × 实验条件 的变体矩阵；
- 在多个检测器上跑检测网格（结果缓存到 detections.jsonl，可断点续跑）；
- 计算干净样本指标、Bootstrap 95% 置信区间；
- 计算各规避手段的攻击成功率（ASR）、分数漂移与 McNemar 配对显著性检验；
- 输出 analysis 所需的全部 DataFrame。
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .attacks import DETERMINISTIC_CONDITIONS, make_variant
from .io_utils import read_jsonl, write_jsonl
from .llm import CachedLLMClient
from .paths import DETECTIONS_FILE, SAMPLES_FILE, VARIANTS_FILE


# ---------------------------------------------------------------------------
# 变体矩阵
# ---------------------------------------------------------------------------

def attack_base_ids(samples: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[str]:
    """语义保持型 LLM 改写臂的作用对象：留出 HC3 测试集 AI + 全部自建 LLM 作文。"""
    ids = [
        s["sample_id"] for s in samples
        if s["label"] == "ai" and (s.get("split") == "test" or s.get("source") == "llm_generated")
    ]
    cap = cfg["attacks"]["llm_paraphrase_n"]
    rng = random.Random(cfg["random_seed"] + 17)
    rng.shuffle(ids)
    return sorted(ids[:cap])


def build_variants(cfg: Dict[str, Any], client: Optional[CachedLLMClient] = None,
                   with_llm: bool = True) -> List[Dict[str, Any]]:
    samples = read_jsonl(SAMPLES_FILE)
    llm_targets = set(attack_base_ids(samples, cfg))
    rows: List[Dict[str, Any]] = []
    seed = cfg["random_seed"]

    for s in samples:
        sid = s["sample_id"]
        common = {
            "sample_id": sid,
            "label": s["label"],
            "source": s.get("source", ""),
            "domain": s.get("domain", ""),
            "split": s.get("split", ""),
        }
        # original
        rows.append({
            "variant_id": f"{sid}::original", "condition": "original",
            "is_attack": False, "text": s["text"], "meta": {}, **common,
        })
        # 确定性攻击臂对全部样本生效（同时用于人类文本 FPR 副作用分析）
        for cond in DETERMINISTIC_CONDITIONS:
            res = make_variant(s["text"], cond, sid, seed, cfg)
            rows.append({
                "variant_id": f"{sid}::{cond}", "condition": cond,
                "is_attack": True, "text": res.text, "meta": res.meta, **common,
            })
        # LLM 深度改写仅对攻击基础集生效
        if with_llm and client is not None and sid in llm_targets:
            res = make_variant(s["text"], "llm_paraphrase", sid, seed, cfg, client=client)
            rows.append({
                "variant_id": f"{sid}::llm_paraphrase", "condition": "llm_paraphrase",
                "is_attack": True, "text": res.text, "meta": res.meta, **common,
            })

    write_jsonl(VARIANTS_FILE, rows)
    return rows


def load_variants() -> List[Dict[str, Any]]:
    return read_jsonl(VARIANTS_FILE)


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------

def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        else:
            fn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def prf_from_counts(c: Dict[str, int]) -> Dict[str, float]:
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / max(tp + fp + tn + fn, 1)
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "specificity": round(specificity, 4),
    }


def evaluate_at_threshold(y_true: Sequence[int], scores: Sequence[float],
                          threshold: float) -> Dict[str, float]:
    preds = [1 if (s is not None and s >= threshold) else 0 for s in scores]
    return prf_from_counts(confusion_counts(y_true, preds))


def bootstrap_ci(y_true: np.ndarray, scores: np.ndarray, threshold: float,
                 n_boot: int = 1000, seed: int = 20261227) -> Dict[str, Tuple[float, float]]:
    """对 F1/FPR/Recall/Accuracy 做按样本有放回 Bootstrap 百分位区间。"""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ("accuracy", "precision", "recall", "f1", "fpr")
    bucket: Dict[str, List[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = evaluate_at_threshold(y_true[idx], scores[idx], threshold)
        for k in keys:
            bucket[k].append(m[k])
    return {
        k: (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4))
        for k, v in bucket.items()
    }


def mcnemar_exact(correct_before: Sequence[bool], correct_after: Sequence[bool]) -> Dict[str, Any]:
    """配对 McNemar 精确检验（双侧二项检验）。

    b = 改前判对、改后判错（攻击得手）；c = 改前判错、改后判对。
    """
    b = sum(1 for x, y in zip(correct_before, correct_after) if x and not y)
    c = sum(1 for x, y in zip(correct_before, correct_after) if (not x) and y)
    n_disc = b + c
    if n_disc == 0:
        p = 1.0
    else:
        p = float(binomtest(min(b, c), n_disc, 0.5).pvalue)
    return {"mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": round(p, 6)}


# ---------------------------------------------------------------------------
# 检测网格（带缓存）
# ---------------------------------------------------------------------------

def _load_detection_keys() -> set:
    rows = read_jsonl(DETECTIONS_FILE)
    return {(r["detector"], r["variant_id"]) for r in rows}


def run_detector_on_variants(detector, variants: List[Dict[str, Any]],
                             batch_size: int = 64) -> int:
    """对给定变体集合运行检测器并追加结果；已存在的 (detector, variant) 跳过。"""
    existing = _load_detection_keys()
    todo = [v for v in variants if (detector.name, v["variant_id"]) not in existing]
    if not todo:
        return 0

    # 支持批量打分的检测器（如 HF）
    if hasattr(detector, "score_many"):
        scores: List[Optional[float]] = []
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            try:
                scores.extend(detector.score_many([v["text"] for v in chunk]))
            except Exception:
                scores.extend([None] * len(chunk))
    else:
        scores = []
        for v in todo:
            try:
                scores.append(detector.score_text(v["text"]))
            except Exception:
                scores.append(None)

    new_rows = []
    for v, s in zip(todo, scores):
        new_rows.append({
            "variant_id": v["variant_id"],
            "sample_id": v["sample_id"],
            "detector": detector.name,
            "condition": v["condition"],
            "label": v["label"],
            "source": v["source"],
            "split": v["split"],
            "score": None if s is None else round(float(s), 6),
            "pred": None if s is None else int(s >= detector.threshold),
            "threshold": round(float(detector.threshold), 6),
        })
    # 追加写，随后整体去重落盘，避免重复运行产生重复行
    old = read_jsonl(DETECTIONS_FILE)
    all_rows = old + new_rows
    dedup = {(r["detector"], r["variant_id"]): r for r in all_rows}
    write_jsonl(DETECTIONS_FILE, list(dedup.values()))
    return len(new_rows)


def load_detections_df() -> pd.DataFrame:
    rows = read_jsonl(DETECTIONS_FILE)
    if not rows:
        return pd.DataFrame(columns=["variant_id", "sample_id", "detector", "condition",
                                     "label", "source", "split", "score", "pred", "threshold"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 汇总分析
# ---------------------------------------------------------------------------

CLEAN_COHORTS = {
    # HC3 问题级留出测试集（域内同分布）
    "hc3_test": lambda d: (d["source"] == "hc3") & (d["split"] == "test"),
    # 真实模板化招聘 JD（仅人类，误报压力集，只解读 FPR）
    "jd_human": lambda d: d["source"] == "jd_real",
    # 自建学生风格 AI 作文（仅 AI，OOD 泛化集，只解读召回）
    "ood_gen": lambda d: d["source"] == "llm_generated",
    # 全部留出评测单元（两类标签齐全，用于综合指标）
    "all_heldout_eval": lambda d: ((d["source"] == "hc3") & (d["split"] == "test"))
                                  | d["source"].isin(["jd_real", "llm_generated"]),
}


def build_clean_metrics(det_df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """每个检测器在三类干净 cohort（仅 original 变体）上的指标与 CI。"""
    orig = det_df[(det_df["condition"] == "original") & det_df["score"].notna()].copy()
    rows: List[Dict[str, Any]] = []
    for detector, g in orig.groupby("detector"):
        threshold = float(g["threshold"].iloc[0])
        for cohort_name, mask_fn in CLEAN_COHORTS.items():
            sub = g[mask_fn(g)]
            if len(sub) == 0:
                continue
            y = (sub["label"] == "ai").astype(int).to_numpy()
            s = sub["score"].astype(float).to_numpy()
            m = evaluate_at_threshold(y, s, threshold)
            # 单标签 cohort 中无定义的指标置空，避免把 0 误读为真实性能
            n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
            if n_pos == 0:
                m["precision"] = m["recall"] = m["f1"] = float("nan")
            if n_neg == 0:
                m["fpr"] = m["specificity"] = m["precision"] = float("nan")
            ci = bootstrap_ci(y, s, threshold, n_boot=cfg["bootstrap_n"], seed=cfg["random_seed"])
            rows.append({
                "detector": detector, "cohort": cohort_name, "n": len(sub),
                "n_human": n_neg, "n_ai": n_pos,
                "threshold": round(threshold, 4), **m,
                "f1_ci": f"[{ci['f1'][0]}, {ci['f1'][1]}]",
                "fpr_ci": f"[{ci['fpr'][0]}, {ci['fpr'][1]}]",
                "recall_ci": f"[{ci['recall'][0]}, {ci['recall'][1]}]",
                "acc_ci": f"[{ci['accuracy'][0]}, {ci['accuracy'][1]}]",
            })
    return pd.DataFrame(rows)


def build_attack_metrics(det_df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """AI 样本在各攻击条件下的召回保持/ASR/分数漂移 + McNemar 检验。

    主分析对象：held-out 评测 cohort（HC3 test AI + 自建 LLM 作文 AI），
    避免在训练集上评估攻击导致召回虚高。
    """
    ai = det_df[(det_df["label"] == "ai") & det_df["score"].notna()].copy()
    base_mask = ((ai["source"] == "hc3") & (ai["split"] == "test")) | (ai["source"] == "llm_generated")
    ai = ai[base_mask]
    rows: List[Dict[str, Any]] = []

    for detector, gd in ai.groupby("detector"):
        thr = float(gd["threshold"].iloc[0])
        orig = gd[gd["condition"] == "original"].set_index("sample_id")
        for cond in ("synonym", "restructure", "colloquial", "typo", "llm_paraphrase"):
            atk = gd[gd["condition"] == cond].set_index("sample_id")
            common = orig.index.intersection(atk.index)
            if len(common) == 0:
                continue
            o = orig.loc[common]
            a = atk.loc[common]
            before_pred = (o["score"].astype(float) >= thr).to_numpy()
            after_pred = (a["score"].astype(float) >= thr).to_numpy()
            before_recall = float(before_pred.mean())
            after_recall = float(after_pred.mean())
            before_score = float(o["score"].astype(float).mean())
            after_score = float(a["score"].astype(float).mean())
            # 对 AI 样本而言“判对”等价于 pred=1，因此 McNemar 的 b 即“检出→漏检”翻转数
            test = mcnemar_exact(list(before_pred), list(after_pred))
            n_detected_before = int(before_pred.sum())
            flips_to_human = int(test["mcnemar_b"])
            # 条件 ASR：仅在改前已被该检测器检出的样本中，改后翻转为人类的比例。
            # 若改前检出数为 0，条件 ASR 无定义（NaN），此时应解读“基线召回不足”，
            # 而不是把“本来就没检出”记作攻击成功。
            asr_conditional = (
                round(flips_to_human / n_detected_before, 4)
                if n_detected_before > 0 else float("nan")
            )
            rows.append({
                "detector": detector,
                "condition": cond,
                "n_pairs": len(common),
                "n_detected_before": n_detected_before,
                "flips_to_human": flips_to_human,
                "threshold": round(thr, 4),
                "recall_before": round(before_recall, 4),
                "recall_after": round(after_recall, 4),
                "asr_conditional": asr_conditional,
                # 无条件“改后被判人类比例”，保留作整体规避率参考，但不能与 ASR 混用
                "evade_rate_after_all": round(1.0 - after_recall, 4),
                "mean_score_before": round(before_score, 4),
                "mean_score_after": round(after_score, 4),
                "score_drop": round(before_score - after_score, 4),
                **test,
            })
    return pd.DataFrame(rows)


def build_human_variant_fpr(det_df: pd.DataFrame) -> pd.DataFrame:
    """人类文本经确定性扰动后的 FPR 变化（攻击副作用/误报稳定性）。

    分三个 cohort 输出：全部人类、HC3 测试人类、JD 模板化压力集人类。
    """
    hu = det_df[(det_df["label"] == "human") & det_df["score"].notna()].copy()
    cohort_masks = {
        "all_human": np.ones(len(hu), dtype=bool),
        "hc3_test_human": ((hu["source"] == "hc3") & (hu["split"] == "test")).to_numpy(),
        "jd_human": (hu["source"] == "jd_real").to_numpy(),
    }
    rows: List[Dict[str, Any]] = []
    for cohort, mask in cohort_masks.items():
        sub = hu[mask]
        for (detector, condition), g in sub.groupby(["detector", "condition"]):
            thr = float(g["threshold"].iloc[0])
            scores = g["score"].astype(float)
            fpr = float((scores >= thr).mean())
            rows.append({
                "cohort": cohort, "detector": detector, "condition": condition,
                "n": len(g), "fpr": round(fpr, 4),
                "mean_score": round(float(scores.mean()), 4),
            })
    return pd.DataFrame(rows)


def build_watermark_table(cfg: Dict[str, Any]):
    from .watermark import run_power_experiment
    return pd.DataFrame(run_power_experiment(cfg))
