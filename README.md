<div align="center">

<img src="images/demo.gif" alt="Vehicle type classifier demo" width="640">

# Vehicle Type Classifier

An end-to-end deep learning project that recognises the type of a vehicle from a single photo. It uses transfer learning on roadside-camera images, a compact TensorFlow Lite model, and a Dockerized API deployed on Render.

<a href="https://vehicle-type-classifier-cnn.onrender.com"><img alt="Try the live demo" src="https://img.shields.io/badge/TRY%20THE%20LIVE%20DEMO-46E3B7?style=for-the-badge"></a>

[Live Demo](https://vehicle-type-classifier-cnn.onrender.com) | [Problem](#1-problem) | [Results](#5-results) | [Run Locally](#9-running-the-api-locally) | [Docker](#10-docker) | [Deployment](#11-cloud-deployment) 

<img alt="Python 3.11" src="https://img.shields.io/badge/PYTHON-3.11-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="TensorFlow 2.22" src="https://img.shields.io/badge/TENSORFLOW-2.22-FF6F00?style=flat-square&logo=tensorflow&logoColor=white">
<img alt="Flask" src="https://img.shields.io/badge/FLASK-API-000000?style=flat-square&logo=flask&logoColor=white">
<img alt="Docker" src="https://img.shields.io/badge/DOCKER-READY-2496ED?style=flat-square&logo=docker&logoColor=white">
<img alt="Render" src="https://img.shields.io/badge/DEPLOYED%20ON-RENDER-46E3B7?style=flat-square">

</div>

## Quick Links

| Resource | Link |
|---|---|
| Live app | [vehicle-type-classifier-cnn.onrender.com](https://vehicle-type-classifier-cnn.onrender.com) (free hosting, the first request after a pause is slow) |
| Training notebook | [Open in Colab](https://colab.research.google.com/github/Mayurkshirsagar-web/vehicle-type-classifier-cnn/blob/main/vechicle_classifier_training.ipynb) |
| Data analysis | [EDA.ipynb](EDA.ipynb) |
| Dataset | [Vehicle Type Image Dataset (VTID1)](https://data.mendeley.com/datasets/r7bthvstxw/1) |

## At a Glance

| Test accuracy | Macro-F1 | Model size | Vehicle types |
|:---:|:---:|:---:|:---:|
| **94.3%** | **0.923** | **17 MB** | **5** |


## Contents

1. [Problem](#1-problem)
2. [Dataset](#2-dataset)
3. [Exploratory data analysis](#3-exploratory-data-analysis)
4. [Model training](#4-model-training)
5. [Results](#5-results)
6. [Project layout and scripts](#6-project-layout-and-scripts)
7. [Installation](#7-installation)
8. [Reproducibility](#8-reproducibility)
9. [Running the API locally](#9-running-the-api-locally)
10. [Docker](#10-docker)
11. [Cloud deployment](#11-cloud-deployment)
12. [Where each project requirement is covered](#12-where-each-project-requirement-is-covered)
13. [Credits](#13-credits)

## 1. Problem

The situation. Roads, parking lots, toll gates and building entrances are watched by fixed cameras that record thousands of vehicles a day. But the footage is just pixels. To do anything useful with it, like counting trucks separately from cars or checking what is coming through a gate, someone first has to know what type each vehicle is. Doing that by eye is slow, tiring and does not scale.

What this project does. It trains an image classifier that looks at one photo of a vehicle and tells you which of five types it is: hatchback, motorcycle, pickup, sedan or SUV. The model sits behind a small web API, so any other program (or a person with curl) can send a photo and get the answer back in a second or two.

Input	one JPG or PNG photo of a single vehicle (file upload or image link)
Output	the predicted type, its probability, and the probability of every class (JSON)

Why it is useful.

1. Traffic counting: counts per vehicle type instead of one "vehicles" number.
2. Parking: tell motorcycles from larger vehicles, or check that a vehicle fits a bay.
3. Gate and access control: compare the detected type with what is registered for that pass.
4. Labelling data: pre-label a big pile of photos, so a person only fixes the mistakes instead of labelling everything from scratch.

How I measure success. The classes are imbalanced (pickup is 36.5% of the data, so always guessing "pickup" is already right 36.5% of the time). Accuracy alone would hide weak classes, so I judge models by macro-F1 (every class counts the same) and show accuracy next to it. The final model reaches 94.3% accuracy and 0.923 macro-F1 on a test set it never saw during tuning (see Results).

Scope. It is trained on about 1,300 cropped photos from fixed roadside cameras, so treat it as a working prototype, not a finished traffic system. It is built for images similar to the training data

## 2. Dataset

**Vehicle Type Image Dataset (VTID1)**, Boonsirisumpun & Surinta, Mendeley Data, CC BY 4.0: <https://data.mendeley.com/datasets/r7bthvstxw/1>

5 classes, 1,310 images. Things that are different from what the dataset page says:

- The dataset page says 1,410 images, but the folders hold **1,310**. I used what is actually in the files.
- One class is called "other vehicles" on the page, but the images are all motorcycles, so I named it `motorcycle`.
- The page says images are 224 x 224. They are not: sizes vary a lot (smallest short side is 80 px, median about 211 px). Every model resizes images when they are loaded.

The dataset is downloaded by hand, see [Reproducibility](#8-reproducibility).

## 3. Exploratory data analysis

Done in `EDA.ipynb`.

| Class | All images | Train | Val | Test | Class weight (train) |
|---|---|---|---|---|---|
| pickup | 478 | 306 | 76 | 96 | 0.55 |
| sedan | 400 | 256 | 64 | 80 | 0.65 |
| hatchback | 181 | 116 | 29 | 36 | 1.44 |
| suv | 129 | 82 | 21 | 26 | 2.04 |
| motorcycle | 122 | 78 | 20 | 24 | 2.15 |
| **total** | **1,310** | **838** | **210** | **262** | |

![class distribution bar chart](images/class_distribution.png)


![sample images, three per class](images/sample_images.png)


What I found:

- No corrupt files (every file opens) and every image is RGB.
- Classes are imbalanced: pickup and sedan are about two thirds of the data, SUV and motorcycle are under 10% each. I handle this with class weights during training, so no images are thrown away.
- Images come from fixed roadside cameras, many look like frames from video. That means near-identical frames can exist (more in the limitations section).
- Some labels are borderline, mostly hatchback / SUV / sedan, so some confusion between them is expected.
- A couple of pickup samples seem to carry a website watermark. Not enough to matter, but noted.
- The smallest images (80 px) are blurry but still readable, so nothing was dropped.

**Split.** Stratified split with seed 42: **64% train / 16% validation / 20% test** (838 / 210 / 262 images). Images are copied into `data/processed/{train,val,test}/<class>/` and every file's split is recorded in `manifest.csv`.

## 4. Model training

Done in `vechicle_classifier_training.ipynb` on Colab (free T4 GPU), because my laptop has no GPU.

All three models use the same setup, so the comparison is fair. Only the base network (and its input size) changes.

- Base: pretrained on ImageNet, frozen at first (MobileNetV2 224 px, EfficientNetB0 224 px, Xception 299 px)
- Head: global average pooling, one hidden Dense layer (ReLU), dropout, final Dense layer with 5 outputs
- Augmentation inside the model (only active in training): horizontal flip, small rotation, small zoom
- Loss: sparse categorical cross-entropy, optimizer: Adam, batch size 32
- Class imbalance: `class_weight` in `fit()` (balanced weights from the training labels)
- The best epoch is kept with a checkpoint on validation accuracy
- Models are compared on **validation macro-F1** (accuracy next to it), because accuracy alone hides weak small classes. The test set is not touched until the end.

### 4.1 Comparing three base models

Default settings (lr 0.001, hidden size 100, dropout 0.2, 10 epochs). I ran this twice, the second time after restarting the notebook.

| Model | Input | Run 1: val acc / macro-F1 | Run 2: val acc / macro-F1 |
|---|---|---|---|
| EfficientNetB0 | 224 | 0.933 / 0.921 | 0.938 / 0.904 |
| MobileNetV2 | 224 | 0.910 / 0.891 | 0.876 / 0.856 |
| Xception | 299 | 0.886 / 0.857 | 0.881 / 0.848 |

EfficientNetB0 was best both times. MobileNetV2 and Xception swapped places between runs, so I treat them as tied. Results move by about 1 to 3 points between runs (the validation set is only 210 images, so one image is about 0.5%). I kept EfficientNetB0 and MobileNetV2 for tuning, MobileNetV2 because it is much smaller.

### 4.2 Tuning the top two

Tuned one setting at a time, 15 epochs per run, judged on validation macro-F1.

**1. Learning rate** (hidden size 100, dropout 0.2)

| Model | lr | Val acc | Val macro-F1 |
|---|---|---|---|
| EfficientNetB0 | 0.0001 | 0.886 | 0.856 |
| EfficientNetB0 | 0.001 | 0.952 | 0.937 |
| EfficientNetB0 | 0.01 | 0.957 | 0.948 |
| MobileNetV2 | 0.0001 | 0.824 | 0.792 |
| MobileNetV2 | 0.001 | 0.910 | 0.888 |
| MobileNetV2 | 0.01 | 0.881 | 0.857 |

0.0001 is too slow. For EfficientNetB0, 0.001 and 0.01 are within noise, so I used **0.001** for both models (safer, and MobileNetV2 is clearly best there).

**2. Hidden layer size** (lr 0.001, dropout 0.2)

| Model | Size | Val acc | Val macro-F1 |
|---|---|---|---|
| EfficientNetB0 | 64 | 0.948 | 0.935 |
| EfficientNetB0 | 100 | 0.952 | 0.930 |
| EfficientNetB0 | 256 | 0.962 | 0.958 |
| MobileNetV2 | 64 | 0.905 | 0.882 |
| MobileNetV2 | 100 | 0.914 | 0.897 |
| MobileNetV2 | 256 | 0.924 | 0.913 |

Both improve with a bigger layer, so **256** for both.

**3. Dropout** (lr 0.001, hidden size 256)

| Model | Dropout | Val acc | Val macro-F1 |
|---|---|---|---|
| EfficientNetB0 | 0.0 | 0.967 | 0.961 |
| EfficientNetB0 | 0.2 | 0.962 | 0.945 |
| EfficientNetB0 | 0.5 | 0.967 | 0.959 |
| MobileNetV2 | 0.0 | 0.905 | 0.881 |
| MobileNetV2 | 0.2 | 0.919 | 0.900 |
| MobileNetV2 | 0.5 | 0.900 | 0.880 |

For EfficientNetB0 the three values are a tie, I took **0.0** (highest score). For MobileNetV2, **0.2** is best by about 2 points.

### 4.3 Final model

After tuning, both best settings were trained once more (15 epochs, seed 42) and the weights saved.

| Model | Input | lr | Hidden | Dropout | Val acc | Val macro-F1 |
|---|---|---|---|---|---|---|
| **EfficientNetB0 (final)** | 224 | 0.001 | 256 | 0.0 | 0.952 | 0.938 |
| MobileNetV2 (runner-up) | 224 | 0.001 | 256 | 0.2 | 0.924 | 0.904 |

EfficientNetB0 is the final model. MobileNetV2 is about 3 points lower but much smaller. The EfficientNetB0 head has 329,221 trainable parameters on top of a frozen base of 4,049,571.

## 5. Results

The test set was used **once**, after all tuning, for the final model only: **accuracy 0.943, macro-F1 0.923** on 262 images (validation was 0.952 / 0.938).

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| hatchback | 0.85 | 0.97 | 0.91 | 36 |
| motorcycle | 1.00 | 1.00 | 1.00 | 24 |
| pickup | 0.98 | 0.95 | 0.96 | 96 |
| sedan | 0.96 | 0.97 | 0.97 | 80 |
| suv | 0.83 | 0.73 | 0.78 | 26 |
| macro average | 0.92 | 0.93 | 0.92 | 262 |

**SUV is the weak class** (recall 0.73): 7 of 26 test SUVs were predicted as hatchback (3), pickup (2) or sedan (2). It is the second smallest class and its boundary with hatchback and sedan is blurry in this data. Motorcycles are easy (no mistakes).

![test set classification report](images/test_report.png)


![test set confusion matrix](images/confusion_matrix.png)


## 6. Project layout and scripts

```
vehicle-type-classifier-cnn/
├── scripts/
│   ├── train.py                        # retrains the final model from the saved best settings
│   ├── convert_to_tflite.py            # Keras weights -> model/best/efficientnetb0.tflite
│   └── predict.py                      # Flask API (runs the .tflite model)
├── EDA.ipynb                           # EDA, data checks, stratified split
├── vechicle_classifier_training.ipynb  # model comparison, tuning, final model, test results (Colab)
├── Dockerfile
├── .dockerignore
├── requirements.txt                    # local environment (notebooks, training)
├── requirements-docker.txt             # small list for the container
├── manifest.csv                        # split (train / val / test) of every image
├── data/
│   └── processed/{train,val,test}/<class>/
├── model/
│   └── best/
│       ├── efficientnetb0_best.weights.h5
│       ├── mobilenetv2_best.weights.h5
│       ├── efficientnetb0.tflite
│       ├── final_model_info.json
│       └── best_models_summary.csv
└── images/                             # pictures used in this README
```

Run every command from the project root (the scripts use paths like `model/best/...`).

| Script | What it does |
|---|---|
| `scripts/train.py` | Retrains the final model with the saved best settings (one command) |
| `scripts/convert_to_tflite.py` | Converts the trained weights to a `.tflite` file for deployment |
| `scripts/predict.py` | Flask API that loads the `.tflite` model and answers requests |

## 7. Installation

You need Python 3.11 (I used 3.11.9).

```bash
git clone https://github.com/Mayurkshirsagar-web/vehicle-type-classifier-cnn.git
cd vehicle-type-classifier-cnn

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

All versions are pinned in `requirements.txt` (TensorFlow 2.22.0, NumPy 2.4.6, and so on). The Colab notebook ran on Python 3.13.18 with TensorFlow 2.22.0 and NumPy 2.4.6, so the two main libraries match.

## 8. Reproducibility

- **Data:** the split images are committed in `data/processed/`, and `manifest.csv` lists the split of every file.

The processed images are already in the repo, so you can run `scripts/train.py` and the API without downloading anything. You only need the raw data to re-run `EDA.ipynb`.

To get the raw data: the dataset has to be downloaded by hand, because the Mendeley file links do not work from a script:

1. Open <https://data.mendeley.com/datasets/r7bthvstxw/1> and click **Download All** (you get `r7bthvstxw-2.zip`).
2. Put the zip in `data/raw/` and extract it, so the images end up in `data/raw/r7bthvstxw-2/r7bthvstxw-1/<class>/`.
3. Optional check of the zip: `certutil -hashfile data\raw\r7bthvstxw-2.zip SHA256` (Windows) or `sha256sum data/raw/r7bthvstxw-2.zip` (Linux). Expected: `<PASTE YOUR ZIP SHA-256 HERE>`
4. Run `EDA.ipynb` from top to bottom. It rebuilds `data/processed/` and `manifest.csv`.

- **Seed:** 42 for the split, NumPy, Python and TensorFlow.
- **Versions:** pinned in `requirements.txt` and `requirements-docker.txt`.
- **Training script:** run `scripts/train.py`:

```bash
python scripts/train.py
```

It reads the best settings from `model/best/final_model_info.json`, trains EfficientNetB0 for 15 epochs on `data/processed`, keeps the best epoch, prints validation accuracy, macro-F1 and a classification report, and saves the weights to `model/retrained/efficientnetb0.weights.h5`. It does not touch the test set, and it does not overwrite `model/best/`. On a laptop CPU it takes about 10 minutes.

My CPU run gave validation accuracy 0.952 and macro-F1 0.935, against 0.952 / 0.938 in the notebook. GPU and CPU runs differ by a point or two, so expect small differences.

- **Saved model:** `model/best/` has the weights I report results for, plus `final_model_info.json` (settings, class order, library versions, SHA-256 of the weights). The saved weights are the source of truth, because a GPU rerun is never bit-for-bit identical.
- **Test set:** used once, at the very end.
- **Class order** (the model outputs 0 to 4): hatchback, motorcycle, pickup, sedan, suv.

The model weights are saved as weights only (`.weights.h5`), and the architecture is rebuilt from code. Saving the whole model failed to reload, because the preprocessing step is a Lambda layer.

## 9. Running the API locally

```bash
python scripts/convert_to_tflite.py
```

Rebuilds the model, loads `model/best/efficientnetb0_best.weights.h5`, drops the three augmentation layers (they do nothing when predicting and the converter cannot handle them) and writes `model/best/efficientnetb0.tflite` (about 17 MB). The converted file is already in the repo, so you only need this if you retrain.

```bash
python scripts/predict.py
```

The API runs on <http://localhost:9696>. Open that address in a browser for a small page with an upload form, or send a request:

```bash
# upload a file
curl -X POST -F "file=@some_car.jpg" http://localhost:9696/predict

# or send an image link
curl -X POST -H "Content-Type: application/json" -d '{"url": "<link to an image>"}' http://localhost:9696/predict
```

(On Windows PowerShell write `curl.exe` instead of `curl`.)

Response (this shows the format, the numbers will differ):

```json
{
  "class": "sedan",
  "probability": 0.9712,
  "all_probabilities": {
    "hatchback": 0.0101,
    "motorcycle": 0.0004,
    "pickup": 0.0053,
    "sedan": 0.9712,
    "suv": 0.0130
  }
}
```

How it works: `scripts/predict.py` loads `model/best/efficientnetb0.tflite` once at startup, resizes the image to 224 x 224, runs the model and applies softmax to the scores. The EfficientNet preprocessing is inside the model, so the image goes in as plain 0-255 pixels.

![curl request to the live URL and its JSON answer](images/api_response.png)


## 10. Docker

The container only needs a small runtime (`ai-edge-litert`, Flask, Pillow, NumPy), not TensorFlow, which keeps the image small. It uses `requirements-docker.txt`.

```bash
docker build -t vehicle-classifier .
docker run -p 9696:9696 vehicle-classifier
```

Then use the same `curl` commands as above on <http://localhost:9696/predict>. The server inside the container is waitress, started with one thread (`--threads=1`), because a single TFLite interpreter can only run one prediction at a time.

![docker build and docker run in the terminal](images/docker_run.png)


## 11. Cloud deployment

The Docker image is deployed on [Render](https://render.com) as a web service (free instance, built straight from this repo's `Dockerfile`, environment variable `PORT=9696`). Pushing to `main` redeploys it automatically.

**Live URL:** <https://vehicle-type-classifier-cnn.onrender.com>

```bash
curl -X POST -F "file=@some_car.jpg" https://vehicle-type-classifier-cnn.onrender.com/predict
```

The free instance goes to sleep after about 15 minutes without requests, so the **first request after a pause can take a while** while it wakes up. Send it once and wait, then it answers normally.

![Render deploy succeeded, service live](images/render_deploy.png)

## step by step guide to setup your own:
1. Push the repo to GitHub.
2. On render.com choose New > Web Service and connect the repo.
3. Runtime: Docker (it uses the Dockerfile in the repo root). Instance type: Free.
4. Add the environment variable PORT = 9696.
5. Click Create Web Service. Render builds the image and gives you a URL.
6. Test it: curl -X POST -F "file=@some_car.jpg" <your-url>/predict

## 12. Where each project requirement is covered

| Requirement | Where |
|---|---|
| Problem description | [Section 1](#1-problem) |
| Data preparation and EDA | [Sections 2 and 3](#2-dataset), `EDA.ipynb` |
| Several models, tuning, model selection | [Section 4](#4-model-training), `vechicle_classifier_training.ipynb` |
| Training exported to a script | `scripts/train.py` ([Section 8](#8-reproducibility)) |
| Reproducibility | [Section 8](#8-reproducibility) |
| Model deployment | [Section 9](#9-running-the-api-locally), `scripts/predict.py` |
| Dependency and environment management | [Section 7](#7-installation), `requirements.txt` |
| Containerization | [Section 10](#10-docker), `Dockerfile` |
| Cloud deployment (with proof) | [Section 11](#11-cloud-deployment) |

## 13. Credits

Dataset: Boonsirisumpun & Surinta, *Vehicle Type Image Dataset (VTID1)*, Mendeley Data, licence CC BY 4.0, <https://data.mendeley.com/datasets/r7bthvstxw/1>.
<!-- paste the full citation from the "Cite" box on the Mendeley page here -->

Models: Keras Applications (MobileNetV2, EfficientNetB0, Xception) with ImageNet weights.