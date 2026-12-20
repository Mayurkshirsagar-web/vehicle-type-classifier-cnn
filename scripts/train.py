import os, json, random
import numpy as np

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_pre

from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight


# all needed PATHS
DATA_DIR = "data/processed"
BEST_DIR = "model/best"
OUT_DIR = "model/retrained"
BATCH_SIZE = 32

# input the the best config stored in model/best
with open(BEST_DIR + "/final_model_info.json") as f:
    CONFIG = json.load(f)

# MODELS format from vechicle_classifier_training.ipynb
MODELS = {
    "efficientnetb0": {"base": EfficientNetB0, "pre": efficientnet_pre},
}


'''
    get_data: loads the train and val folders as batches of images resized to
    size x size, and works out class weights from the training labels.
    Returns: train data, val data, class names, class weights.
'''
def get_data(size):

    # train data is shuffled with the fixed seed
    train_ds = keras.utils.image_dataset_from_directory(DATA_DIR + "/train", image_size=(size, size), batch_size=BATCH_SIZE, seed=CONFIG["seed"])
    val_ds = keras.utils.image_dataset_from_directory(DATA_DIR + "/val", image_size=(size, size), batch_size=BATCH_SIZE, shuffle=False)

    class_names = train_ds.class_names

    labels = np.concatenate([y.numpy() for _, y in train_ds])
    weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    class_weights = dict(enumerate(weights))

    '''
    cache keeps decoded images in memory after the first epoch (faster),
    prefetch prepares the next batch while the current one trains
    '''
    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, class_names, class_weights


'''
    make_model: builds and compiles the network using the settings in cfg
    (the saved JSON by default), so the architecture always matches the best model.
'''
def make_model(cfg=CONFIG):

    name = cfg["model"]
    size = cfg["input_size"]

    base_model = MODELS[name]["base"](
        weights="imagenet", include_top=False, input_shape=(size, size, 3))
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

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"]
    )
    return model


'''
    main: the full training run. Loads data, builds the model with the best
    config, trains it, keeps the best epoch's weights, and prints val results.
'''
def main():

    tf.keras.utils.set_random_seed(CONFIG["seed"])
    print("TensorFlow:", tf.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"))

    train_ds, val_ds, class_names, class_weights = get_data(CONFIG["input_size"])

    model = make_model()
    model.summary()

    os.makedirs(OUT_DIR, exist_ok=True)
    path = OUT_DIR + "/" + CONFIG["model"] + ".weights.h5"

    checkpoint = keras.callbacks.ModelCheckpoint(
        path, save_weights_only=True, save_best_only=True,
        monitor="val_accuracy", mode="max"
    )

    model.fit(train_ds, validation_data=val_ds, epochs=CONFIG["epochs"], class_weight=class_weights, callbacks=[checkpoint])

    # go back to the best epoch, then score it on the validation set
    model.load_weights(path)
    y_true = np.concatenate([y.numpy() for _, y in val_ds])
    y_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)
    print("val accuracy:", round((y_true == y_pred).mean(), 3))
    print("val macro-F1:", round(f1_score(y_true, y_pred, average="macro"), 3))
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("saved:", path)


if __name__ == "__main__":
    main()