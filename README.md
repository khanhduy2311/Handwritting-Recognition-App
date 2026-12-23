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
