import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from faceDT import predict
from LSTMClassifier import main as train
from models.fusion import TransformerModel
from preprocessing.audio import extract_mfcc
from preprocessing.images import image_to_tensor, resize_images
from util import data_load, read_csv


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_train_and_predict(self):
        csv = self.root / "train.csv"
        checkpoint = self.root / "model.pth"
        rows = [[i, -i, i % 2] for i in range(20)]
        np.savetxt(csv, rows, delimiter=",")
        x, _, val, _, _ = data_load(csv)
        self.assertEqual((len(x), len(val)), (18, 2))
        self.assertTrue(torch.allclose(x.mean(0), torch.zeros(1, 2), atol=1e-6))

        args = ["train", str(csv), "--epochs", "1", "--checkpoint", str(checkpoint)]
        with patch("sys.argv", args):
            train()
        features = read_csv(csv)[:, :-1]
        results = predict(features, checkpoint)
        self.assertEqual(results.shape, (20, 2))
        torch.testing.assert_close(results.sum(1), torch.ones(20))
        # A sample's prediction must not depend on other rows in the input CSV.
        torch.testing.assert_close(predict(features[:1], checkpoint), results[:1])
        with self.assertRaisesRegex(ValueError, "Expected 2 features"):
            predict(features[:, :1], checkpoint)

    def test_header_and_missing_label(self):
        csv = self.root / "data.csv"
        csv.write_text("x1,x2,y\n2,,0\n1,2,1\n", encoding="utf-8")
        self.assertEqual(read_csv(csv, header=True).tolist(), [[2, 0, 0], [1, 2, 1]])
        csv.write_text("1,2,\n1,2,0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing class label"):
            data_load(csv)

    def test_images(self):
        source = self.root / "example.png"
        Image.new("L", (16, 10)).save(source)
        resize_images(self.root, self.root / "resized", (12, 12))
        with Image.open(self.root / "resized" / source.name) as image:
            self.assertEqual((image.mode, image.size), ("RGB", (12, 12)))
        self.assertEqual(image_to_tensor(source).shape, (1, 3, 224, 224))

    def test_audio_partial_second(self):
        audio = self.root / "sample.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(np.zeros(20000, dtype=np.int16).tobytes())
        features = np.stack(list(extract_mfcc(audio)))
        self.assertEqual(features.shape[:2], (2, 20))

    def test_fusion(self):
        model = TransformerModel(12, 8, 4, nhead=2, num_layers=1)
        self.assertEqual(model(torch.randn(3, 2, 12)).shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
