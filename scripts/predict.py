import io, json
import numpy as np
import requests
from PIL import Image
from flask import Flask, request, jsonify
from ai_edge_litert.interpreter import Interpreter

BEST_DIR = "model/best/"

# settings saved with the best model
with open(BEST_DIR + "final_model_info.json") as f:
    CONFIG = json.load(f)

CLASS_NAMES = CONFIG["class_names"]
SIZE = CONFIG["input_size"]

# load the tflite model once when the app starts
interpreter = Interpreter(model_path=BEST_DIR + CONFIG["model"] + ".tflite")
interpreter.allocate_tensors()
input_index = interpreter.get_input_details()[0]["index"]
output_index = interpreter.get_output_details()[0]["index"]


def load_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((SIZE, SIZE), Image.BILINEAR)
    x = np.array(img, dtype="float32")
    return np.array([x])


def softmax(scores):
    e = np.exp(scores - scores.max())
    return e / e.sum()


def predict_vehicle_class(img_bytes):
    x = load_image(img_bytes)

    interpreter.set_tensor(input_index, x)
    interpreter.invoke()
    scores = interpreter.get_tensor(output_index)[0]   # raw scores
    probs = softmax(scores)                            # turn into probabilities

    best = int(np.argmax(probs))
    return {
        "class": CLASS_NAMES[best],
        "probability": round(float(probs[best]), 4),
        "all_probabilities": {
            name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)
        },
    }


app = Flask("vehicle_classifier")

@app.route("/", methods=["GET"])
def home():
    return """
    <h2>Vehicle type classifier</h2>
    <p>Classes: hatchback, motorcycle, pickup, sedan, suv</p>
    <p><b>API:</b> <code>POST /predict</code> with an image file (form field <code>file</code>)
    or JSON <code>{"url": "image link"}</code>. Returns the class and probabilities.</p>
    <p>Try it:</p>
    <form action="/predict" method="post" enctype="multipart/form-data">
      <input type="file" name="file" accept="image/*">
      <button type="submit">Predict</button>
    </form>
    """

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