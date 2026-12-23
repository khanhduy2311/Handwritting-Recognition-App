# Handwritten digit recognition

Draw a single digit from 0 to 9 in the browser. A Flask app turns the drawing into a 28 × 28 grayscale image and sends it through a convolutional neural network trained on MNIST.

## Run locally

From the repository root, create and activate a virtual environment.

```sh
python -m venv .venv
```

On Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, run `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python handwritting-recognition.py
```

Open [localhost:5000](http://127.0.0.1:5000/) once the server starts. Draw a digit near the center of the canvas, then click **Predict**. Use **Clear** before trying another digit.

## First run and saved model

The first run downloads MNIST if needed, trains for three epochs and saves `mnist_cnn.h5` in the working directory. Later runs load this file directly. To retrain, stop the server and rename the file before starting again.

Set `DIGIT_MODEL_PATH` to choose a trusted local checkpoint such as `models/digit.keras`. The default is `mnist_cnn.h5`. Debug mode is off by default. Set `DIGIT_DEBUG=1` only for local debugging.

## Drawing controls

Draw with a mouse, finger or stylus. **Undo** restores a stroke or a cleared canvas. You can also press Ctrl+Z or Cmd+Z. The browser keeps up to 20 edits in memory until you reload.

**Save PNG** downloads the 280 × 280 drawing locally. **Predict** sends it to the Flask server and displays the three highest model scores. A high score can still be wrong, especially with blank or off-center drawings.

## Prediction API

Send a JSON object with an `image` field containing a base64 PNG data URL to `POST /predict`. The following example uses a drawing saved as `digit.png`.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

encoded = base64.b64encode(Path("digit.png").read_bytes()).decode("ascii")
payload = json.dumps({"image": "data:image/png;base64," + encoded}).encode()
request = Request("http://127.0.0.1:5000/predict", data=payload,
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=30) as response:
    print(json.load(response))
```

The response contains the integer `prediction` and three `matches`, each with a `digit` and a `score` between 0 and 1. Invalid input returns HTTP 400. The server returns HTTP 413 when the request exceeds 2 MiB or an image dimension exceeds 2048 pixels.

## Tests

Run `python -m unittest discover -v` from the repository root. The tests use synthetic images and mock the model or dataset, so no MNIST download is needed. Run `node --check static/draw.js` to check JavaScript syntax.
