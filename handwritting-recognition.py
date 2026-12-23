import os
import io
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image, ImageOps
import tensorflow as tf

# Model setup
def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Only training requires the MNIST dataset.
MODEL_PATH = os.environ.get("DIGIT_MODEL_PATH", "mnist_cnn.h5")
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
else:
    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, -1)
    model = create_model()
    model.fit(x_train, y_train, epochs=3, validation_split=0.1, verbose=1)
    os.makedirs(os.path.dirname(os.path.abspath(MODEL_PATH)), exist_ok=True)
    model.save(MODEL_PATH)

# UI

app = Flask(__name__, root_path=os.path.dirname(os.path.abspath(__file__)))

app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Request exceeds 2 MiB."), 413


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    source = data.get("image") if isinstance(data, dict) else None
    if not isinstance(source, str) or not source.startswith("data:image/png;base64,"):
        return jsonify(error="Expected a PNG data URL in the image field."), 400
    try:
        raw = base64.b64decode(source.partition(",")[2], validate=True)
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            if max(image.size) > 2048:
                return jsonify(error="Image dimensions exceed 2048 pixels."), 413
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", image.size, "white")
            img = Image.alpha_composite(background, rgba).convert("L")
    except (ValueError, OSError, Image.DecompressionBombError):
        return jsonify(error="Could not decode the PNG image."), 400
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))
    pred = model.predict(arr)[0]
    digit = int(np.argmax(pred))
    matches = [{"digit": int(i), "score": float(pred[i])}
               for i in np.argsort(-pred, kind="stable")[:3]]
    return jsonify(prediction=digit, matches=matches)

if __name__ == "__main__":
    app.run(debug=os.environ.get("DIGIT_DEBUG") == "1")
