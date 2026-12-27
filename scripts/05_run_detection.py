"""步骤 05：在变体矩阵上运行全部检测器，结果增量写入 detections.jsonl。

检测器：
  1) rule_rubric   规则可解释基线（全变体）
  2) tfidf_lr      TF-IDF+LR（全变体）
  3) stylo_rf      风格随机森林（全变体）
  4) hf_roberta_zh 开源中文 RoBERTa（核心子集，CPU 较慢，可用 --skip-hf 跳过）
  5) llm_judge     DeepSeek 评审（分层子集，缓存调用，可用 --skip-judge 跳过）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextlab.config import load_config  # noqa: E402
from aitextlab.detectors import (  # noqa: E402
    HFRobertaDetector, LLMJudgeDetector, RuleDetector, StyloRFDetector, TfidfLRDetector,
)
from aitextlab.experiments import load_variants, run_detector_on_variants  # noqa: E402
from aitextlab.io_utils import read_jsonl  # noqa: E402
from aitextlab.llm import CachedLLMClient  # noqa: E402
from aitextlab.paths import MODELS_DIR, PROCESSED_DIR, ensure_dirs  # noqa: E402


def _hf_subset(variants, cfg):
    """HF 只跑：全部 original + AI 攻击基础集的全部条件 + HC3 测试人类的扰动变体。"""
    ai_base = {
        v["sample_id"] for v in variants
        if v["label"] == "ai" and (
            (v["source"] == "hc3" and v["split"] == "test") or v["source"] == "llm_generated")
    }
    human_test = {
        v["sample_id"] for v in variants
        if v["label"] == "human" and v["source"] == "hc3" and v["split"] == "test"
    }
    out = []
    for v in variants:
        if v["condition"] == "original":
            out.append(v)
        elif v["sample_id"] in ai_base:
            out.append(v)
        elif v["sample_id"] in human_test and v["condition"] in (
                "synonym", "restructure", "colloquial", "typo"):
            out.append(v)
    return out


def _judge_subset(variants, cfg):
    """LLM 评审子集：每类 40 个干净样本 + 攻击基础 AI 的三个攻击条件。"""
    n_per = cfg["detectors"]["judge_subset_per_class"]
    df = pd.DataFrame(variants)
    clean = df[df["condition"] == "original"]
    human = clean[clean["label"] == "human"].sample(
        n=min(n_per, len(clean[clean["label"] == "human"])), random_state=cfg["random_seed"])
    ai = clean[clean["label"] == "ai"].sample(
        n=min(n_per, len(clean[clean["label"] == "ai"])), random_state=cfg["random_seed"])
    ids = set(human["variant_id"]) | set(ai["variant_id"])
    ai_ids = set(ai["sample_id"])
    attack_conds = set(cfg["detectors"]["judge_attack_conditions"]) - {"original"}
    for v in variants:
        if v["variant_id"] in ids:
            continue
        if (v["label"] == "ai" and v["sample_id"] in ai_ids
                and v["condition"] in attack_conds):
            ids.add(v["variant_id"])
    return [v for v in variants if v["variant_id"] in ids]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--only", default="", help="只运行指定检测器名（逗号分隔）")
    args = parser.parse_args(argv)

    ensure_dirs()
    cfg = load_config()
    variants = load_variants()
    if not variants:
        print("[05] 未找到 variants.jsonl，请先运行 03_build_variants.py")
        return 1
    print(f"[05] 载入变体 {len(variants)} 条")

    only = {x.strip() for x in args.only.split(",") if x.strip()}

    # ---- 三个本地模型检测器：全量 ----
    local_detectors = [
        RuleDetector.load(MODELS_DIR / "rule_rubric.pkl"),
        TfidfLRDetector.load(MODELS_DIR / "tfidf_lr.pkl"),
        StyloRFDetector.load(MODELS_DIR / "stylo_rf.pkl"),
    ]
    for det in local_detectors:
        if only and det.name not in only:
            continue
        n = run_detector_on_variants(det, variants)
        print(f"[05] {det.name}: 新评分 {n} 条（阈值 {det.threshold:.4f}）")

    # ---- 开源 RoBERTa：核心子集 ----
    if not args.skip_hf and (not only or "hf_roberta_zh" in only):
        hf = HFRobertaDetector(
            model_id=cfg["detectors"]["hf_model"],
            endpoint=cfg["detectors"]["hf_endpoint"],
            max_length=cfg["detectors"]["hf_max_length"],
        ).load()
        if hf.available:
            subset = _hf_subset(variants, cfg)
            n = run_detector_on_variants(hf, subset)
            print(f"[05] hf_roberta_zh: 新评分 {n} 条（子集 {len(subset)}，阈值 {hf.threshold:.4f}）")
        else:
            print(f"[05] hf_roberta_zh 跳过：{hf.load_error}")

    # ---- LLM 评审：子集 + 缓存 ----
    if not args.skip_judge and (not only or "llm_judge" in only):
        client = CachedLLMClient(model=cfg["llm"]["judge_model"])
        if client.available:
            judge = LLMJudgeDetector(client=client)
            subset = _judge_subset(variants, cfg)
            n = run_detector_on_variants(judge, subset)
            print(f"[05] llm_judge: 新评分 {n} 条（子集 {len(subset)}，"
                  f"API 调用={client.calls}，缓存命中={client.cache_hits}，错误={client.errors}）")
        else:
            print("[05] llm_judge 跳过：未配置 DEEPSEEK_API_KEY")

    print("[05] 检测网格完成 -> data/processed/detections.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
