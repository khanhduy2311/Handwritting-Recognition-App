import base64
import io
import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import tensorflow as tf


def png(width, height):
    buffer = io.BytesIO()
    Image.new("RGBA", (width, height)).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class RequestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = Path(__file__).with_name("handwritting-recognition.py")
        with (
            patch.dict(os.environ, DIGIT_MODEL_PATH=str(script)),
            patch.object(tf.keras.models, "load_model") as load,
        ):
            cls.client = runpy.run_path(str(script))["app"].test_client()
            cls.model = load.return_value

    def test_bad_inputs(self):
        for body in [{}, [], {"image": 5}, {"image": "data:image/png;base64,!!"},
                     {"image": "data:image/png;base64,AAAA"}]:
            with self.subTest(body=body):
                response = self.client.post("/predict", json=body)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())
        self.model.predict.assert_not_called()

    def test_size_limits(self):
        for value in [png(2049, 1), "a" * (2 * 1024 * 1024)]:
            response = self.client.post("/predict", json={"image": value})
            self.assertEqual(response.status_code, 413)
            self.assertIn("error", response.get_json())
        self.model.predict.assert_not_called()
