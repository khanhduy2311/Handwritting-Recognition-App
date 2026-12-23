import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf


SCRIPT = Path(__file__).with_name("handwritting-recognition.py")


class StartupTests(unittest.TestCase):
    def test_first_run_creates_checkpoint_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "models" / "digit.keras"
            sample = np.full((1, 28, 28), 255, dtype=np.uint8)
            dataset = ((sample, np.array([1])), None)
            with (
                patch.dict(os.environ, DIGIT_MODEL_PATH=str(checkpoint)),
                patch.object(tf.keras.datasets.mnist, "load_data", return_value=dataset),
                patch.object(tf.keras, "Sequential") as network,
            ):
                runpy.run_path(str(SCRIPT))
            self.assertTrue(checkpoint.parent.is_dir())
            model = network.return_value
            model.save.assert_called_once_with(str(checkpoint))
            pixels = model.fit.call_args.args[0]
            self.assertEqual(pixels.shape, (1, 28, 28, 1))
            self.assertTrue((pixels == 1).all())

    def test_page_and_assets(self):
        with (
            patch.dict(os.environ, DIGIT_MODEL_PATH=str(SCRIPT)),
            patch.object(tf.keras.models, "load_model"),
        ):
            client = runpy.run_path(str(SCRIPT))["app"].test_client()
        page = client.get("/").get_data(as_text=True)
        for asset in ("/static/style.css", "/static/draw.js"):
            self.assertIn(asset, page)
            with client.get(asset) as response:
                self.assertEqual(response.status_code, 200)
