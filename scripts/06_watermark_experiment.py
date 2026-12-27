"""步骤 06：KGW 风格水印功效/衰减模拟 + 对真实样本的同方案探针。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextlab.config import load_config  # noqa: E402
from aitextlab.experiments import build_watermark_table  # noqa: E402
from aitextlab.io_utils import read_jsonl, write_csv  # noqa: E402
from aitextlab.paths import SAMPLES_FILE, TABLES_DIR, ensure_dirs  # noqa: E402
from aitextlab.watermark import text_watermark_probe  # noqa: E402


def main(argv=None) -> int:
    ensure_dirs()
    cfg = load_config()

    sim = build_watermark_table(cfg)
    write_csv(sim, TABLES_DIR / "watermark_simulation.csv")
    print(f"[06] 水印蒙特卡洛实验 {len(sim)} 组 -> watermark_simulation.csv")
    wm = sim[(sim.condition == "watermarked") & (sim.length == 200)]
    for _, r in wm.iterrows():
        print(f"      长度200 编辑率{int(r.edit_rate*100):>2}%: 平均z={r.mean_z:>7.3f} "
              f"检出率={r.detect_rate:.2f}")

    samples = read_jsonl(SAMPLES_FILE)
    probes = []
    for s in samples:
        p = text_watermark_probe(s["text"], cfg)
        probes.append({
            "sample_id": s["sample_id"], "label": s["label"], "source": s["source"],
            "scheme_aligned": False, **p,
        })
    df = pd.DataFrame(probes)
    write_csv(df, TABLES_DIR / "watermark_probes.csv")
    print(f"[06] 真实样本文本探针 {len(df)} 条 -> watermark_probes.csv")
    print("[06] 注意：探针使用实验密钥/字符方案，与任何真实平台水印不对齐，"
          "结果仅用于演示检测原理与误读风险。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
