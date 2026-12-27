import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from aitextlab.experiments import (  # noqa: E402
    bootstrap_ci, build_attack_metrics, confusion_counts, evaluate_at_threshold,
    mcnemar_exact, prf_from_counts,
)


class TestMetrics(unittest.TestCase):
    def test_perfect_classifier(self):
        y = [0, 0, 1, 1]
        s = [0.1, 0.2, 0.8, 0.9]
        m = evaluate_at_threshold(y, s, 0.5)
        self.assertEqual(m["f1"], 1.0)
        self.assertEqual(m["fpr"], 0.0)
        self.assertEqual(m["accuracy"], 1.0)

    def test_all_wrong_counts(self):
        c = confusion_counts([0, 1], [1, 0])
        self.assertEqual(c, {"tp": 0, "fp": 1, "tn": 0, "fn": 1})
        m = prf_from_counts(c)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["precision"], 0.0)

    def test_mcnemar_symmetry(self):
        before = [True, True, False, False, True]
        after = [True, False, False, True, False]
        r = mcnemar_exact(before, after)
        self.assertEqual(r["mcnemar_b"], 2)  # 判对 -> 判错
        self.assertEqual(r["mcnemar_c"], 1)  # 判错 -> 判对
        self.assertTrue(0 <= r["mcnemar_p"] <= 1)

    def test_conditional_asr_definition(self):
        # 4 个 AI 样本：改前检出 2 个；改写后 1 个翻转漏检、1 个保持；
        # 另有 1 个改前漏检但改后“被判 AI”（c），验证 ASR 不把基线漏检计入成功。
        rows = []
        plan = {
            "s1": (0.90, 0.20), "s2": (0.80, 0.70),
            "s3": (0.30, 0.20), "s4": (0.40, 0.90),
        }
        for sid, (so, sa) in plan.items():
            common = {"sample_id": sid, "detector": "d1", "label": "ai",
                      "source": "hc3", "split": "test", "threshold": 0.5}
            rows.append({"variant_id": sid + "::original", "condition": "original",
                         "score": so, "pred": int(so >= .5), **common})
            rows.append({"variant_id": sid + "::llm_paraphrase", "condition": "llm_paraphrase",
                         "score": sa, "pred": int(sa >= .5), **common})
        df = pd.DataFrame(rows)
        out = build_attack_metrics(df, {})
        r = out[out["condition"] == "llm_paraphrase"].iloc[0]
        self.assertEqual(r["n_pairs"], 4)
        self.assertEqual(r["n_detected_before"], 2)
        self.assertEqual(r["mcnemar_b"], 1)
        self.assertEqual(r["mcnemar_c"], 1)
        self.assertAlmostEqual(r["asr_conditional"], 0.5, places=3)
        self.assertAlmostEqual(r["evade_rate_after_all"], 0.5, places=3)

    def test_bootstrap_ci_order(self):
        y = np.array([0] * 20 + [1] * 20)
        s = np.array([0.2] * 20 + [0.8] * 20)
        ci = bootstrap_ci(y, s, 0.5, n_boot=200, seed=1)
        lo, hi = ci["f1"]
        self.assertLessEqual(lo, 1.0)
        self.assertGreaterEqual(hi, lo)


if __name__ == "__main__":
    unittest.main()
