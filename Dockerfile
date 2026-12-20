FROM python:3.11-slim

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# the app and the tflite model only
COPY scripts/predict.py .
COPY model/best/efficientnetb0.tflite model/best/
COPY model/best/final_model_info.json model/best/

EXPOSE 9696

ENTRYPOINT ["waitress-serve", "--threads=1", "--listen=0.0.0.0:9696", "predict:app"]