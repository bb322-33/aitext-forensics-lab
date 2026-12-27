"""步骤 03：总装 samples.jsonl，并生成 样本×条件 变体矩阵 variants.jsonl。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextlab.config import load_config  # noqa: E402
from aitextlab.corpus import assemble_samples  # noqa: E402
from aitextlab.experiments import attack_base_ids, build_variants  # noqa: E402
from aitextlab.io_utils import write_csv  # noqa: E402
from aitextlab.llm import CachedLLMClient  # noqa: E402
from aitextlab.paths import TABLES_DIR, ensure_dirs  # noqa: E402
import pandas as pd  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="跳过 LLM 深度改写臂")
    args = parser.parse_args(argv)

    ensure_dirs()
    cfg = load_config()

    samples = assemble_samples()
    by_label = pd.Series([s["label"] for s in samples]).value_counts().to_dict()
    by_source = pd.Series([s["source"] for s in samples]).value_counts().to_dict()
    print(f"[03] 总装样本 {len(samples)} 条：label={by_label} source={by_source}")

    client = None
    with_llm = False
    if not args.no_llm:
        client = CachedLLMClient()
        if client.available:
            with_llm = True
        else:
            print("[03] 未配置 Key，跳过 llm_paraphrase 变体（其余四个确定性攻击臂正常生成）。")

    targets = attack_base_ids(samples, cfg)
    print(f"[03] LLM 改写臂目标样本 {len(targets)} 条（留出 HC3 测试 AI + 自建 AI 作文）")

    variants = build_variants(cfg, client=client, with_llm=with_llm)
    cond_counts = pd.Series([v["condition"] for v in variants]).value_counts().to_dict()
    print(f"[03] 变体总数 {len(variants)}：{cond_counts}")

    manifest = pd.DataFrame([{
        "sample_id": s["sample_id"], "source": s["source"], "domain": s.get("domain", ""),
        "genre": s.get("genre", ""), "label": s["label"], "model": s.get("model", ""),
        "split": s.get("split", ""), "n_chars": len(s["text"]),
        "prompt": s.get("prompt", "")[:200], "provenance": s.get("provenance", ""),
    } for s in samples])
    write_csv(manifest, TABLES_DIR / "dataset_manifest.csv")
    print("[03] 数据清单 -> outputs/tables/dataset_manifest.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
