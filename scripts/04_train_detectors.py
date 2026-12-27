"""步骤 04：在 HC3 训练/验证划分上拟合规则校准、TF-IDF+LR、风格随机森林。

模型持久化到 outputs/models/，供 05 实验与 Flask 辅助工具复用。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextlab.config import load_config  # noqa: E402
from aitextlab.detectors import RuleDetector, StyloRFDetector, TfidfLRDetector  # noqa: E402
from aitextlab.io_utils import read_jsonl, write_csv  # noqa: E402
from aitextlab.paths import MODELS_DIR, PROCESSED_DIR, TABLES_DIR, ensure_dirs  # noqa: E402


def main(argv=None) -> int:
    ensure_dirs()
    cfg = load_config()
    samples = read_jsonl(PROCESSED_DIR / "samples.jsonl")
    train = [s for s in samples if s.get("split") == "train"]
    val = [s for s in samples if s.get("split") == "val"]
    print(f"[04] 训练集 {len(train)}，验证集 {len(val)}")

    rule = RuleDetector().fit(train, val, cfg)
    rule.save(MODELS_DIR / "rule_rubric.pkl")
    print(f"[04] rule_rubric 阈值={rule.threshold:.4f}（验证集 FPR 校准目标 "
          f"{cfg['detectors']['calibrate_fpr']}）")

    tfidf = TfidfLRDetector(max_features=cfg["detectors"]["tfidf_max_features"]).fit(train, val, cfg)
    tfidf.save(MODELS_DIR / "tfidf_lr.pkl")
    print(f"[04] tfidf_lr 阈值={tfidf.threshold:.4f}")

    rf = StyloRFDetector(n_trees=cfg["detectors"]["rf_trees"]).fit(train, val, cfg)
    rf.save(MODELS_DIR / "stylo_rf.pkl")
    write_csv(rf.importances_, TABLES_DIR / "feature_importance.csv")
    print(f"[04] stylo_rf 阈值={rf.threshold:.4f}；Top5 重要特征：")
    for _, r in rf.importances_.head(5).iterrows():
        print(f"      {r['feature']:<28} {r['importance']:.4f}")

    summary = {
        "n_train": len(train), "n_val": len(val),
        "train_label_counts": {k: sum(1 for s in train if s["label"] == k) for k in ("human", "ai")},
        "val_label_counts": {k: sum(1 for s in val if s["label"] == k) for k in ("human", "ai")},
        "thresholds": {
            "rule_rubric": rule.threshold, "tfidf_lr": tfidf.threshold, "stylo_rf": rf.threshold,
        },
    }
    (TABLES_DIR / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[04] 完成。下一步：python scripts/05_run_detection.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
