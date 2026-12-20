import io, json
import numpy as np
import requests
from PIL import Image
from flask import Flask, request, jsonify

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_pre

BEST_DIR = "model/best/"

# settings saved with the best model
with open(BEST_DIR + "final_model_info.json") as f:
    CONFIG = json.load(f)

CLASS_NAMES = CONFIG["class_names"]
SIZE = CONFIG["input_size"]

MODELS = {
    "efficientnetb0": {"base": EfficientNetB0, "pre": efficientnet_pre},
}


# same architecture as train.py
def make_model(cfg=CONFIG):
    name = cfg["model"]
    size = cfg["input_size"]

    base_model = MODELS[name]["base"](weights="imagenet", include_top=False, input_shape=(size, size, 3))
    base_model.trainable = False

    model = keras.Sequential([
        keras.Input(shape=(size, size, 3)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.Lambda(MODELS[name]["pre"]),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(cfg["inner_size"], activation="relu"),
        layers.Dropout(cfg["dropout"]),
        layers.Dense(cfg["num_classes"]),
    ], name=name + "_vehicle_clf")
    return model


# load the model once when the app starts, not on every request
model = make_model()
model.load_weights(BEST_DIR + CONFIG["weights_file"])


def load_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    img = img.resize((SIZE, SIZE), Image.BILINEAR)

    x = np.array(img, dtype="float32")

    return np.array([x])


def predict_vehicle_class(img_bytes):
    x = load_image(img_bytes)
    scores = model.predict(x, verbose=0)[0]       # raw scores
    probs = tf.nn.softmax(scores).numpy()         # turn into probabilities

    best = int(np.argmax(probs))
    return {
        "class": CLASS_NAMES[best],
        "probability": round(float(probs[best]), 4),
        "all_probabilities": {
            name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)
        },
    }


app = Flask("vehicle_classifier")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # get the image bytes using either an uploaded file or a url
        if "file" in request.files:
            img_bytes = request.files["file"].read()
        else:
            data = request.get_json(silent=True) or {}
            if "url" not in data:
                return jsonify({"error": "send a file or JSON with 'url'"}), 400
            img_bytes = requests.get(data["url"], timeout=10).content

        # run the model and send back the answer
        return jsonify(predict_vehicle_class(img_bytes))

    except Exception as e:
        return jsonify({"error": "could not read image: " + str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9696)