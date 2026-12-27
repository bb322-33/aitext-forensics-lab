import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aitextlab.features import (  # noqa: E402
    CharNgramLM, analyze_text, extract_style_features, split_sentences,
)


class TestFeatures(unittest.TestCase):
    def test_split_sentences(self):
        s = "第一句很长。第二句！第三句？还有第四段\n换行。"
        sents = split_sentences(s)
        self.assertGreaterEqual(len(sents), 4)
        self.assertTrue(all(x for x in sents))

    def test_empty_text_zero_vector(self):
        f = extract_style_features("")
        self.assertEqual(f["n_chars"], 0)
        self.assertEqual(f["sent_len_cv"], 0.0)
        self.assertIn("ai_phrase_per_100", f)

    def test_ai_text_scores_higher_than_colloquial(self):
        ai = ("首先，人工智能在当今社会具有重要意义。其次，技术发展日新月异，"
              "为行业注入新活力。综上所述，我们要全面提升能力，迎接广阔前景。")
        human = ("昨天夜宵摊的烤茄子放多了蒜，我跟老板念叨了两句。他嘿嘿一笑，"
                 "又送了我们两串韭菜。风一吹，炭火味飘得满街都是。")
        sa = analyze_text(ai)
        sh = analyze_text(human)
        self.assertGreater(sa.rule_score, sh.rule_score)
        self.assertGreater(len(sa.ai_phrase_hits), len(sh.ai_phrase_hits))

    def test_lm_surprisal_finite(self):
        lm = CharNgramLM().fit(["这是一段用于训练语言模型的中文文本，包含若干句子。"] * 10)
        v = lm.mean_surprisal("这是另一段完全不同的测试文本。")
        self.assertTrue(v > 0)
        self.assertLess(v, 100)
        self.assertTrue(lm.perplexity("测试文本") > 1)


if __name__ == "__main__":
    unittest.main()
