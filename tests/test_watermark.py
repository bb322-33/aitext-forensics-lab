import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aitextlab.watermark import (  # noqa: E402
    apply_token_edits, is_green, run_power_experiment, sample_stream, watermark_z,
)
import random  # noqa: E402


class TestWatermark(unittest.TestCase):
    def test_green_deterministic_and_bounded(self):
        a = is_green(1, 2, 0.5, "k")
        b = is_green(1, 2, 0.5, "k")
        self.assertEqual(a, b)
        self.assertIsInstance(a, bool)

    def test_null_stream_z_near_zero(self):
        rng = random.Random(0)
        zs = []
        for t in range(60):
            stream = sample_stream(rng, 300, 5000, 0.5, 2.0, "k", watermarked=False)
            z, _, T = watermark_z(stream, 0.5, "k", 5000)
            self.assertEqual(T, 299)
            zs.append(z)
        mean_z = sum(zs) / len(zs)
        self.assertAlmostEqual(mean_z, 0.0, delta=0.4)

    def test_watermarked_stream_z_high(self):
        rng = random.Random(1)
        zs = []
        for t in range(30):
            stream = sample_stream(rng, 300, 5000, 0.5, 2.0, "k", watermarked=True)
            z, _, _ = watermark_z(stream, 0.5, "k", 5000)
            zs.append(z)
        self.assertGreater(sum(zs) / len(zs), 2.0)

    def test_edits_reduce_length_and_z(self):
        rng = random.Random(2)
        stream = sample_stream(rng, 200, 5000, 0.5, 2.0, "k", True)
        edited = apply_token_edits(stream, random.Random(3), 0.3, 5000)
        self.assertLessEqual(len(edited), len(stream) + int(200 * 0.1))
        z0, _, _ = watermark_z(stream, 0.5, "k", 5000)
        z1, _, _ = watermark_z(edited, 0.5, "k", 5000)
        self.assertGreater(z0, z1)

    def test_power_experiment_table(self):
        cfg = {"random_seed": 7, "watermark": {
            "vocab_size": 2000, "gamma": 0.5, "delta": 2.0, "z_threshold": 4.0,
            "lengths": [80, 160], "edit_rates": [0.0, 0.2], "n_trials": 20,
            "key": "test"}}
        rows = run_power_experiment(cfg)
        self.assertEqual(len(rows), 2 * 2 * 2)
        self.assertTrue(all(0 <= r["detect_rate"] <= 1 for r in rows))


if __name__ == "__main__":
    unittest.main()
