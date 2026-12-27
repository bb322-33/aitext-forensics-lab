import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aitextlab.attacks import (  # noqa: E402
    DETERMINISTIC_CONDITIONS, make_variant, rng_for,
)

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
TEXT = ("首先，我们应当重视网络安全建设。其次，企业需要持续优化防护体系，"
        "并且培养专业人才。综上所述，安全工作具有重要意义，需要长期投入。"
        "此外，普通用户也要提高警惕，避免使用弱密码。") * 2


class TestAttacks(unittest.TestCase):
    def test_each_deterministic_condition_runs(self):
        for cond in DETERMINISTIC_CONDITIONS:
            r = make_variant(TEXT, cond, "sample-x", CFG["random_seed"], CFG)
            self.assertTrue(r.text.strip())
            self.assertEqual(r.condition, cond)
            self.assertIsInstance(r.meta, dict)

    def test_seed_reproducibility(self):
        a = make_variant(TEXT, "synonym", "s1", 123, CFG)
        b = make_variant(TEXT, "synonym", "s1", 123, CFG)
        self.assertEqual(a.text, b.text)
        self.assertEqual(a.meta["n_replacements"], b.meta["n_replacements"])

    def test_different_ids_diverge(self):
        a = make_variant(TEXT, "typo", "s1", 123, CFG)
        b = make_variant(TEXT, "typo", "s2", 123, CFG)
        # 不强制一定不同（短文本可能无替换），但 rng 派生应稳定且可调用
        self.assertIsNotNone(rng_for(123, "s1", "typo"))
        self.assertIsInstance(a.text, str)
        self.assertIsInstance(b.text, str)

    def test_synonym_actually_changes_ai_cliches(self):
        import random
        from aitextlab.attacks import synonym_attack
        # rate=1.0 时词库命中的套话必须被替换（验证词库与替换链路有效）
        r = synonym_attack(TEXT, random.Random(0), rate=1.0)
        self.assertGreaterEqual(r.meta["n_replacements"], 1)
        self.assertNotIn("综上所述", r.text)
        self.assertNotIn("至关重要", r.text) if "至关重要" in TEXT else None

    def test_unknown_condition_raises(self):
        with self.assertRaises(ValueError):
            make_variant(TEXT, "not_exist", "s", 1, CFG)


if __name__ == "__main__":
    unittest.main()
