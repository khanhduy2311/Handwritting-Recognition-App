"""Check saved-model startup without downloading data or training a network."""
import base64
import io
import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf
from PIL import Image


class SavedModelTest(unittest.TestCase):
    def test_offline_prediction(self):
        script = Path(__file__).with_name("handwritting-recognition.py")
        exists = Path.exists

        def has_checkpoint(path):
            return str(path) == "mnist_cnn.h5" or exists(Path(path))

        with (
            patch.dict(os.environ, DIGIT_MODEL_PATH='mnist_cnn.h5'),
            patch.object(tf.keras.datasets.mnist, "load_data",
                         side_effect=AssertionError("Unexpected dataset access")),
            patch.object(tf.keras.models, "load_model") as load,
            patch("os.path.exists", side_effect=has_checkpoint),
        ):
            client = runpy.run_path(str(script))["app"].test_client()
            load.assert_called_once_with("mnist_cnn.h5", compile=False)

        model = load.return_value
        model.predict.return_value = np.eye(10)[[7]]
        image = io.BytesIO()
        Image.new("L", (280, 280), 255).save(image, "PNG")
        encoded = base64.b64encode(image.getvalue()).decode("ascii")
        response = client.post("/predict", json={"image": "data:image/png;base64," + encoded})
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["prediction"], 7)
        self.assertEqual(len(body["matches"]), 3)
        self.assertEqual(body["matches"][0], {"digit": 7, "score": 1.0})
        pixels = model.predict.call_args.args[0]
        self.assertEqual(pixels.shape, (1, 28, 28, 1))
        self.assertEqual(pixels.dtype, np.float32)
        self.assertFalse(pixels.any())


if __name__ == "__main__":
    unittest.main()
