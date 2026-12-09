"""Tests for training audio augmentation (inference/training/augment.py)."""

import sys
import unittest

import numpy as np

sys.path.insert(0, "/app")
sys.path.insert(0, "/training")

import augment  # noqa: E402

SR = 16000


def _speechlike(seconds: float, seed: int = 0) -> bytes:
    """Amplitude-modulated harmonic tone at a speech-ish level, as pcm16."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 140.0
    sig = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    env = 0.5 * (1 + np.sin(2 * np.pi * 3.0 * t))
    x = 0.25 * sig * env / np.max(np.abs(sig)) + 0.002 * rng.standard_normal(t.size)
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def _arr(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64)


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a ** 2)))


class TestAugment(unittest.TestCase):
    def test_deterministic(self) -> None:
        pcm = _speechlike(2.0)
        a = augment.augment_pcm16(pcm, seed=7)
        b = augment.augment_pcm16(pcm, seed=7)
        self.assertEqual(a, b)
        outs = {augment.augment_pcm16(pcm, seed=s) for s in range(1, 6)}
        self.assertGreater(len(outs), 1)

    def test_format(self) -> None:
        pcm = _speechlike(3.0)
        n_in = len(pcm) // 2
        for seed in range(20):
            out = augment.augment_pcm16(pcm, seed=seed)
            self.assertEqual(len(out) % 2, 0)
            n_out = len(out) // 2
            self.assertGreater(n_out, 0.88 * n_in, f"seed {seed}")
            self.assertLess(n_out, 1.12 * n_in, f"seed {seed}")

    def test_not_silent_not_clipped_to_death(self) -> None:
        pcm = _speechlike(3.0)
        rin = _rms(_arr(pcm))
        for seed in range(20):
            out = _arr(augment.augment_pcm16(pcm, seed=seed))
            r = _rms(out)
            self.assertGreater(r, 0.1 * rin, f"seed {seed}")
            self.assertLess(r, 10 * rin, f"seed {seed}")
            clipped = float(np.mean(np.abs(out) >= 32767))
            self.assertLess(clipped, 0.01, f"seed {seed}")

    def test_short_input(self) -> None:
        out = augment.augment_pcm16(_speechlike(0.3), seed=3)
        self.assertEqual(len(out) % 2, 0)

    def test_aug_copies(self) -> None:
        self.assertEqual(augment.AUG_COPIES, 2)


if __name__ == "__main__":
    unittest.main()
