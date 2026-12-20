import tensorflow as tf
from tensorflow import keras

from train import make_model, CONFIG, BEST_DIR

SIZE = CONFIG["input_size"]

# load the model with the best weights
model = make_model()
model.load_weights(BEST_DIR + "/" + CONFIG["weights_file"])

# droping the 3 augmentation layers, the converter can't handle them
infer = keras.Sequential([keras.Input(shape=(SIZE, SIZE, 3))] + model.layers[3:])

# convert and save
infer.export("tflite_tmp")
tflite_model = tf.lite.TFLiteConverter.from_saved_model("tflite_tmp").convert()

with open(BEST_DIR + "/" + CONFIG["model"] + ".tflite", "wb") as f:
    f.write(tflite_model)
print("saved")