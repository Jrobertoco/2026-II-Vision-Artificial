from pathlib import Path

from ultralytics import YOLO
import time
import os


MODELOS = ["yolov8n.pt", "yolo11n.pt", "yolo26n.pt"]

DATASET = "african-wildlife.yaml"
PROJECT = "resultados_actividad8"
carpeta = r"C:\Users\Roberto.Cardenas\OneDrive - AUO Mobility Solutions Corporation\Documents\MCD\vision\Sesion 8"

for modelo_nombre in MODELOS:

    ruta_modelo = os.path.join(carpeta, modelo_nombre)
    modelo = YOLO(ruta_modelo)
    nombre = modelo_nombre.replace(".pt", "")
    print(f"Evaluando modelo: {modelo_nombre}")
    inicio = time.perf_counter()

    modelo.train(
        data=DATASET,
        epochs=30,
        imgsz=320,
        batch=16,
        seed=0,
        device="cpu",
        patience=0,
        optimizer="auto",
        project=PROJECT,
        name=nombre,
        exist_ok=True,
        plots=True
    )

    tiempo = time.perf_counter() - inicio

    print(f"{nombre}: {tiempo:.2f} segundos")