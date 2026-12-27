"""步骤 01：下载/抽样 HC3-Chinese，构建 JD 人类压力集。

用法：
    python scripts/01_build_corpus.py
    python scripts/01_build_corpus.py --jd-source D:/path/to/jds_clean.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextlab.config import load_config  # noqa: E402
from aitextlab.corpus import build_hc3_samples, build_jd_samples  # noqa: E402
from aitextlab.paths import ensure_dirs  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jd-source", default=None, help="jds_clean.csv 的路径（仅首次抽样需要）")
    args = parser.parse_args(argv)

    ensure_dirs()
    cfg = load_config()

    hc3 = build_hc3_samples(cfg)
    n_h = sum(1 for r in hc3 if r["label"] == "human")
    n_a = sum(1 for r in hc3 if r["label"] == "ai")
    print(f"[01] HC3 样本：{len(hc3)} 条（human={n_h}, ai={n_a}）")

    jd = build_jd_samples(cfg, source_csv=args.jd_source)
    print(f"[01] JD 人类压力样本：{len(jd)} 条 -> data/raw/jd_human_sample.csv")
    print("[01] 完成。下一步：python scripts/02_generate_ai_corpus.py")


if __name__ == "__main__":
    main()
