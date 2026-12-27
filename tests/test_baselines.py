"""Offline tests with tiny, randomly initialized encoders and synthetic motion."""
from io import BytesIO
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np
import torch
from transformers import T5Config, T5EncoderModel

from asl3d.contrast import report, select_pairs
from asl3d.data import Clip, features, read_motion, shard_path
from asl3d.download import subsets
from asl3d.model import DIM, Generator, configuration
from asl3d.train import Buckets, collate, masked_mse


def tiny(name):
    cfg = configuration(name)
    cfg.update(d=12, layers=1, heads=2, max_frames=10, dropout=0.)
    text = T5EncoderModel(T5Config(vocab_size=32, d_model=12, num_heads=2,
                                    d_kv=6, num_layers=1, d_ff=24))
    return Generator(cfg, text)


class GeneratorTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.inputs = (torch.tensor([[2, 3, 1], [8, 1, 0]]),
                       torch.tensor([[1, 1, 1], [1, 1, 0]]),
                       torch.tensor([[True] * 4, [True, True, True, False]]))
        self.target = torch.randn(2, 4, DIM)

    def test_train_and_reload(self):
        for name in ("parallel", "autoregressive"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                model = tiny(name).train()
                self.assertFalse(model.text.training)
                loss = masked_mse(model(*self.inputs, self.target), self.target, self.inputs[-1])
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertIsNotNone(model.out.weight.grad)
                self.assertTrue(all(p.grad is None for p in model.text.parameters()))
                model.eval()
                model.mu.fill_(0.25)
                model.sd.fill_(2.)
                expected = model.generate(*self.inputs)
                path = Path(tmp) / "test.safetensors"
                model.save(path, 12)
                restored = Generator.load(path, model.text)
                self.assertEqual(restored.config["step"], 12)
                torch.testing.assert_close(restored.generate(*self.inputs), expected, rtol=0, atol=0)

    def test_causal_shift_and_free_running(self):
        model = tiny("autoregressive").eval()
        first = model(*self.inputs, self.target)
        other = self.target.clone()
        other[:, 1:] += 3
        torch.testing.assert_close(first[:, :2], model(*self.inputs, other)[:, :2])
        rollout = model.generate(*self.inputs)
        torch.testing.assert_close(first[:, 0], rollout[:, 0], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(model(*self.inputs, rollout), rollout, atol=2e-6, rtol=1e-5)

    def test_parallel_never_reads_targets(self):
        model = tiny("parallel").eval()
        torch.testing.assert_close(model(*self.inputs), model(*self.inputs, self.target))

    def test_buckets_and_mask(self):
        a = next(iter(Buckets([8, 3, 2, 10], 2, 4)))
        self.assertIn(a, [[2, 1], [0, 3]])
        with self.assertRaises(ValueError):
            Buckets([1], 2, 1)
        x, mask, _ = collate([(torch.ones(2, DIM), "a"), (torch.ones(1, DIM), "b")])
        x[1, 1] = 1000
        self.assertEqual(masked_mse(x, torch.zeros_like(x), mask).item(), 1.)


class DataTest(unittest.TestCase):
    def test_pose_layout(self):
        aa = np.zeros((2, 53, 3), dtype=np.float32)
        aa[:, 0, 1] = 2
        aa[1, 22, 2] = np.pi / 2
        ex = np.arange(20, dtype=np.float32).reshape(2, 10)
        x = features(aa, ex)
        self.assertEqual(x.shape, (2, DIM))
        np.testing.assert_allclose(x[0, :6], [1, 0, 0, 0, 1, 0])
        np.testing.assert_allclose(x[1, 126:132], [0, 1, 0, -1, 0, 0], atol=1e-6)
        np.testing.assert_array_equal(x[:, -10:], ex)

    def test_indexed_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.tar"
            data = BytesIO()
            np.savez(data, axis_angle=np.zeros((8, 53, 3)), expression=np.arange(80).reshape(8, 10),
                     T=8, fps=25)
            item = tarfile.TarInfo("clip.npz")
            item.size = data.tell()
            data.seek(0)
            with tarfile.open(path, "w") as tar:
                tar.addfile(item, data)
            clip = Clip("x", "ytasl", "a.tar", item.name, 512, item.size, 2, 6)
            x = read_motion(path, clip, 3)
            self.assertEqual(x.shape, (3, DIM))
            np.testing.assert_equal(x[:, -10], [20, 30, 40])
            with self.assertRaises(ValueError):
                shard_path(tmp, "../other.tar")

    def test_download_scope(self):
        files, labels = subsets(["index"], "how2sign")
        self.assertFalse(any(".tar" in name for name in files))
        self.assertEqual(labels, ["metadata/how2sign.jsonl"])
        files, _ = subsets(["motions"], "how2sign")
        self.assertEqual(set(files), {"fused/how2sign/*.tar", "fused/how2sign_extra/*.tar"})

    def test_pairing_is_distinct_from_two_individual_choices(self):
        clips = [Clip(str(i), "test", "a.tar", "x", 512, 1, 0, 1, text=t)
                 for i, t in enumerate(("How do you tell them?", "When do you tell them?"))]
        self.assertEqual(len(select_pairs(clips)), 2)
        summary = report([[8., 4.], [9., -1.], [0., 0.]])
        self.assertEqual(summary, dict(pairs=3, joint_correct=2, both_correct=1,
                                       same_choice=1, joint_tied=1))


if __name__ == "__main__":
    unittest.main()
