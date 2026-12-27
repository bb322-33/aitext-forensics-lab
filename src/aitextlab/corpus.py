"""对照语料构建：HC3-Chinese（人类/ChatGPT 配对问答）+ 真实 JD 模板化压力集 + LLM 作文。

HC3 数据集：Hello-SimpleAI/HC3-Chinese，CC-BY-SA，
论文《How Close is ChatGPT to Human Experts?》(arXiv:2301.07597)。
本模块只做下载、清洗、按固定种子抽样与格式转换，不改动原文内容。
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from .config import load_config
from .io_utils import read_jsonl, sha1_text, write_jsonl
from .paths import PROCESSED_DIR, RAW_DIR, SAMPLES_FILE


# ---------------------------------------------------------------------------
# HC3 下载与解析
# ---------------------------------------------------------------------------

def download_hc3(url: str, dest: Path) -> Path:
    """流式下载 HC3 all.jsonl；已存在且非空则跳过。"""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".jsonl.part")
    with requests.get(url, stream=True, timeout=(20, 120)) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    return dest


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    return [text] if text else []


def parse_hc3(path: Path) -> List[Dict[str, Any]]:
    """展平为 每条答案一行 的记录。"""
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            question = (row.get("question") or "").strip()
            domain = row.get("source") or row.get("domain") or "unknown"
            for label, key in (("human", "human_answers"), ("ai", "chatgpt_answers")):
                for ans in _as_list(row.get(key)):
                    records.append(
                        {
                            "question": question,
                            "text": ans,
                            "label": label,
                            "domain": domain,
                            "qid": sha1_text(f"{domain}::{question}")[:16],
                        }
                    )
    return records


def _split_for_qid(qid: str, seed: int, ratios: Dict[str, float]) -> str:
    """以问题为单位确定性划分 train/val/test，避免同一问题答案跨集合泄漏。"""
    h = int(sha1_text(f"{seed}::{qid}"), 16) % 10000 / 10000.0
    train_cut = ratios["train"]
    val_cut = train_cut + ratios["val"]
    if h < train_cut:
        return "train"
    if h < val_cut:
        return "val"
    return "test"


def build_hc3_samples(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    hcfg = cfg["hc3"]
    raw_path = Path(hcfg["raw_file"])
    if not raw_path.is_absolute():
        from .paths import ROOT
        raw_path = ROOT / raw_path
    download_hc3(hcfg["url"], raw_path)

    records = parse_hc3(raw_path)
    lo, hi = hcfg["min_chars"], hcfg["max_chars"]
    seen = set()
    cleaned: List[Dict[str, Any]] = []
    for r in records:
        text = r["text"].replace("\r\n", "\n").replace("\r", "\n").strip()
        if not (lo <= len(text) <= hi):
            continue
        h = sha1_text(text)
        if h in seen:
            continue
        seen.add(h)
        r = dict(r)
        r["text"] = text
        cleaned.append(r)

    rng = random.Random(cfg["random_seed"])
    per = hcfg["per_class_per_domain"]
    picked: List[Dict[str, Any]] = []
    domains = sorted({r["domain"] for r in cleaned})
    counters = {"human": 0, "ai": 0}
    for domain in domains:
        for label in ("human", "ai"):
            pool = [r for r in cleaned if r["domain"] == domain and r["label"] == label]
            rng.shuffle(pool)
            for r in pool[:per]:
                counters[label] += 1
                picked.append(
                    {
                        "sample_id": f"hc3_{domain}_{label[0]}{counters[label]:04d}",
                        "source": "hc3",
                        "domain": domain,
                        "genre": f"hc3_{domain}_qa",
                        "label": label,
                        "text": r["text"],
                        "prompt": r["question"],
                        "model": "human" if label == "human" else "chatgpt",
                        "split": _split_for_qid(r["qid"], cfg["random_seed"], hcfg["split_ratios"]),
                        "provenance": f"Hello-SimpleAI/HC3-Chinese CC-BY-SA; domain={domain}; qid={r['qid']}",
                    }
                )
    out = PROCESSED_DIR / "samples_hc3.jsonl"
    write_jsonl(out, picked)
    return picked


# ---------------------------------------------------------------------------
# 真实 JD 模板化人类文本（误报压力集，已脱敏）
# ---------------------------------------------------------------------------

JD_SOURCE_DEFAULT = Path(r"D:\projects\cybersec-job-analysis\data\processed\jds_clean.csv")
JD_FIELDS = ["jd_id", "title", "city", "role_family", "jd_text"]


def build_jd_samples(cfg: Dict[str, Any], source_csv: Path | str | None = None) -> List[Dict[str, Any]]:
    jcfg = cfg["jd"]
    dest = Path(jcfg["source_csv"])
    if not dest.is_absolute():
        from .paths import ROOT
        dest = ROOT / dest

    if not dest.exists():
        src = Path(source_csv) if source_csv else JD_SOURCE_DEFAULT
        if not src.exists():
            raise FileNotFoundError(
                f"找不到 JD 来源 {src}，且 {dest} 不存在；可用 --jd-source 指定 jds_clean.csv"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    df = pd.read_csv(dest)
    # 优先使用真实采集、非合成数据
    if "is_synthetic" in df.columns:
        real = df[df["is_synthetic"] == False].copy()  # noqa: E712
        if len(real) >= jcfg["n_samples"]:
            df = real
    df = df[df["jd_text"].fillna("").str.len() >= 120]
    df = df.sample(n=min(jcfg["n_samples"], len(df)), random_state=cfg["random_seed"])

    # 只保留最小必要字段，剔除公司名/URL 等，落实最小数据原则
    keep = [c for c in JD_FIELDS if c in df.columns]
    df[keep].to_csv(dest, index=False, encoding="utf-8-sig")

    rows: List[Dict[str, Any]] = []
    for i, (_, r) in enumerate(df.iterrows(), start=1):
        rows.append(
            {
                "sample_id": f"jd_real_{i:03d}",
                "source": "jd_real",
                "domain": "job_description",
                "genre": "招聘启事（高度模板化人类文本）",
                "label": "human",
                "text": str(r["jd_text"]).strip(),
                "prompt": str(r.get("title", "")),
                "model": "human",
                "split": "ood_stress",
                "provenance": "脱敏后的公开招聘信息（国家人社部招聘网站），仅保留岗位文本",
            }
        )
    write_jsonl(PROCESSED_DIR / "samples_jd.jsonl", rows)
    return rows


# ---------------------------------------------------------------------------
# 总装
# ---------------------------------------------------------------------------

def assemble_samples() -> List[Dict[str, Any]]:
    """合并 HC3 + JD + LLM 作文为统一 samples.jsonl。"""
    rows: List[Dict[str, Any]] = []
    for name in ("samples_hc3.jsonl", "samples_jd.jsonl", "samples_llm.jsonl"):
        p = PROCESSED_DIR / name
        part = read_jsonl(p)
        rows.extend(part)
    # 统一字段顺序
    fields = [
        "sample_id", "source", "domain", "genre", "label", "text", "prompt",
        "model", "split", "provenance",
    ]
    normalized = []
    for r in rows:
        normalized.append({k: r.get(k, "") for k in fields} | {k: v for k, v in r.items() if k not in fields})
    write_jsonl(SAMPLES_FILE, normalized)
    return normalized


def load_samples() -> List[Dict[str, Any]]:
    return read_jsonl(SAMPLES_FILE)
