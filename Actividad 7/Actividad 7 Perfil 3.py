import os
import gc
import random
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.applications import (
    VGG16,
    ResNet50,
    MobileNetV2
)

from tensorflow.keras.applications.vgg16 import (
    preprocess_input as preprocess_vgg
)

from tensorflow.keras.applications.resnet50 import (
    preprocess_input as preprocess_resnet
)

from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as preprocess_mobilenet
)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


# ============================================================
# 1. CONFIGURACION GENERAL
# ============================================================
# ============================================================
# CONFIGURACION DE DIRECTORIOS
# ============================================================

def seleccionar_dataset():

    root = tk.Tk()
    root.withdraw()

    carpeta = filedialog.askdirectory(
        title="Selecciona la carpeta del dataset GTSRB"
    )

    root.destroy()

    if not carpeta:
        raise SystemExit(
            "No se selecciono ninguna carpeta."
        )

    dataset_dir = Path(carpeta)

    # Verificar archivos CSV
    train_csv = dataset_dir / "Train.csv"
    test_csv = dataset_dir / "Test.csv"

    if not train_csv.is_file():
        raise FileNotFoundError(
            f"No se encontro Train.csv en:\n{dataset_dir}"
        )

    if not test_csv.is_file():
        raise FileNotFoundError(
            f"No se encontro Test.csv en:\n{dataset_dir}"
        )

    print("\nDataset seleccionado correctamente")
    print("Ruta:", dataset_dir)

    return dataset_dir


DATASET_DIR = seleccionar_dataset()

BASE_DIR = Path(__file__).resolve().parent

RESULTADOS_DIR = BASE_DIR / "resultados"

RESULTADOS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


IMG_SIZE = 96
NUM_CLASSES = 43
IMAGENES_POR_CLASE = 150
BATCH_SIZE = 16
SEED = 42

# Para pruebas iniciales puedes usar un numero menor.
# None significa utilizar todo el conjunto oficial de prueba.
MAX_TEST_IMAGES = None

MODELOS = [
    "VGG16",
    "ResNet50",
    "MobileNetV2"
]

CONDICIONES = [
    "Dia",
    "Atardecer",
    "Noche"
]

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 2. CARGA DE IMAGENES
# ============================================================

def cargar_imagen(ruta):

    imagen = cv2.imread(str(ruta))

    if imagen is None:
        raise FileNotFoundError(
            f"No se pudo cargar: {ruta}"
        )

    imagen = cv2.cvtColor(
        imagen,
        cv2.COLOR_BGR2RGB
    )

    imagen = cv2.resize(
        imagen,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return imagen


# ============================================================
# CARGA DEL DATASET
# ============================================================

def cargar_dataset():

    print("\n========== CARGANDO DATASET ==========")

    train_csv = pd.read_csv(
        DATASET_DIR / "Train.csv"
    )

    test_csv = pd.read_csv(
        DATASET_DIR / "Test.csv"
    )

    # Verificar columnas necesarias
    columnas = {"ClassId", "Path"}

    if not columnas.issubset(train_csv.columns):
        raise ValueError(
            "Train.csv no contiene ClassId y Path"
        )

    if not columnas.issubset(test_csv.columns):
        raise ValueError(
            "Test.csv no contiene ClassId y Path"
        )

    # Seleccionar imagenes por clase
    muestras = []

    for clase in range(NUM_CLASSES):

        datos_clase = train_csv[
            train_csv["ClassId"] == clase
        ]

        cantidad = min(
            IMAGENES_POR_CLASE,
            len(datos_clase)
        )

        if cantidad == 0:
            raise ValueError(
                f"No hay imagenes para la clase {clase}"
            )

        seleccion = datos_clase.sample(
            n=cantidad,
            random_state=SEED
        )

        muestras.append(seleccion)

    train_df = pd.concat(
        muestras,
        ignore_index=True
    )

    # Seleccionar imagenes de prueba
    if MAX_TEST_IMAGES is not None:

        test_df, _ = train_test_split(
            test_csv,
            train_size=MAX_TEST_IMAGES,
            stratify=test_csv["ClassId"],
            random_state=SEED
        )

    else:
        test_df = test_csv

    # Funcion interna para cargar imagenes
    def cargar_dataframe(df):

        imagenes = []
        etiquetas = []

        for _, fila in df.iterrows():

            ruta_relativa = Path(
                str(fila["Path"]).replace("\\", "/")
            )

            ruta_imagen = DATASET_DIR / ruta_relativa

            if not ruta_imagen.is_file():
                raise FileNotFoundError(
                    f"No se encontro la imagen:\n{ruta_imagen}"
                )

            imagen = cargar_imagen(
                ruta_imagen
            )

            imagenes.append(imagen)

            etiquetas.append(
                int(fila["ClassId"])
            )

        return (
            np.asarray(imagenes, dtype=np.uint8),
            np.asarray(etiquetas, dtype=np.int32)
        )

    print("\nCargando imagenes de entrenamiento...")

    X_train, y_train = cargar_dataframe(
        train_df
    )

    print("Cargando imagenes de prueba...")

    X_test, y_test = cargar_dataframe(
        test_df
    )

    # Separar validacion
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train
    )

    print("\n========== RESUMEN DATASET ==========")

    print("Entrenamiento:", len(X_train))
    print("Validacion:", len(X_val))
    print("Prueba:", len(X_test))

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )

    def cargar_dataframe(df):

        imagenes = []
        etiquetas = []

        for _, fila in df.iterrows():

            ruta = DATASET_DIR / fila["Path"]

            imagen = cargar_imagen(ruta)

            imagenes.append(imagen)
            etiquetas.append(int(fila["ClassId"]))

        return (
            np.asarray(imagenes, dtype=np.uint8),
            np.asarray(etiquetas, dtype=np.int32)
        )

    print("Cargando entrenamiento...")

    X_train, y_train = cargar_dataframe(train_df)

    print("Cargando prueba...")

    X_test, y_test = cargar_dataframe(test_df)

    # Separacion de validacion.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train
    )

    print("Entrenamiento:", len(X_train))
    print("Validacion:", len(X_val))
    print("Prueba:", len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# 3. SIMULACION DE ILUMINACION
# ============================================================

def modificar_gamma(imagen, gamma):

    imagen_normalizada = imagen.astype(
        np.float32
    ) / 255.0

    resultado = np.power(
        imagen_normalizada,
        gamma
    )

    return np.uint8(
        np.clip(resultado * 255, 0, 255)
    )


def simular_atardecer(imagen):

    # Reducir iluminacion.
    imagen = modificar_gamma(
        imagen,
        gamma=1.5
    )

    imagen = cv2.convertScaleAbs(
        imagen,
        alpha=0.80,
        beta=0
    )

    return imagen


def simular_noche(imagen, rng):

    imagen = modificar_gamma(
        imagen,
        gamma=2.2
    )

    imagen = cv2.convertScaleAbs(
        imagen,
        alpha=0.45,
        beta=0
    )

    ruido = rng.normal(
        loc=0,
        scale=8,
        size=imagen.shape
    )

    imagen = imagen.astype(
        np.float32
    ) + ruido

    imagen = np.clip(
        imagen,
        0,
        255
    )

    return imagen.astype(np.uint8)


def aplicar_iluminacion(imagenes, condicion):

    rng = np.random.default_rng(SEED)

    if condicion == "Dia":
        return imagenes.copy()

    resultado = []

    for imagen in imagenes:

        if condicion == "Atardecer":

            modificada = simular_atardecer(
                imagen
            )

        elif condicion == "Noche":

            modificada = simular_noche(
                imagen,
                rng
            )

        else:
            raise ValueError(
                f"Condicion desconocida: {condicion}"
            )

        resultado.append(modificada)

    return np.asarray(
        resultado,
        dtype=np.uint8
    )


# ============================================================
# 4. CARGA DE MODELOS PREENTRENADOS
# ============================================================

def cargar_modelo(nombre):

    print(f"\nCargando arquitectura: {nombre}")

    if nombre == "VGG16":

        modelo = VGG16(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )

        preprocess = preprocess_vgg

    elif nombre == "ResNet50":

        modelo = ResNet50(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )

        preprocess = preprocess_resnet

    elif nombre == "MobileNetV2":

        modelo = MobileNetV2(
            weights="imagenet",
            include_top=False,
            pooling="avg",
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )

        preprocess = preprocess_mobilenet

    else:
        raise ValueError(
            "Arquitectura no soportada"
        )

    modelo.trainable = False

    print("Parametros:", modelo.count_params())

    return modelo, preprocess


# ============================================================
# 5. EXTRACCION DE CARACTERISTICAS
# ============================================================

def extraer_caracteristicas(
    modelo,
    preprocess,
    imagenes
):

    caracteristicas = []

    for inicio in range(
        0,
        len(imagenes),
        BATCH_SIZE
    ):

        lote = imagenes[
            inicio:inicio + BATCH_SIZE
        ]

        lote = lote.astype(np.float32)

        lote = preprocess(lote)

        features = modelo.predict(
            lote,
            verbose=0
        )

        caracteristicas.append(features)

    return np.concatenate(
        caracteristicas,
        axis=0
    )


# ============================================================
# 6. ENTRENAMIENTO DEL CLASIFICADOR
# ============================================================

def entrenar_clasificador(
    X_train_features,
    y_train
):

    # Misma cabeza lineal para todas las arquitecturas.
    clasificador = make_pipeline(
        StandardScaler(),

        LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
            random_state=SEED
        )
    )

    clasificador.fit(
        X_train_features,
        y_train
    )

    return clasificador


# ============================================================
# 7. EVALUACION
# ============================================================

def evaluar_modelo(
    clasificador,
    caracteristicas,
    etiquetas
):

    predicciones = clasificador.predict(
        caracteristicas
    )

    accuracy = accuracy_score(
        etiquetas,
        predicciones
    )

    return accuracy, predicciones


# ============================================================
# 8. MATRIZ DE CONFUSION
# ============================================================

def guardar_matriz_confusion(
    y_real,
    y_pred,
    modelo,
    condicion
):

    matriz = confusion_matrix(
        y_real,
        y_pred,
        labels=np.arange(NUM_CLASSES)
    )

    fig, ax = plt.subplots(
        figsize=(13, 11)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=np.arange(NUM_CLASSES)
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        include_values=False,
        colorbar=True
    )

    ax.set_title(
        f"{modelo} - {condicion}"
    )

    plt.tight_layout()

    ruta = RESULTADOS_DIR / (
        f"confusion_{modelo}_{condicion}.png"
    )

    plt.savefig(
        ruta,
        dpi=200
    )

    plt.close(fig)


# ============================================================
# 9. COMPARACION DE ARQUITECTURAS
# ============================================================

def graficar_comparacion(df):

    tabla = df.pivot(
        index="Modelo",
        columns="Condicion",
        values="Accuracy"
    )

    tabla = tabla.reindex(
        index=MODELOS,
        columns=CONDICIONES
    )

    ax = tabla.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        "Robustez ante condiciones de iluminacion"
    )

    ax.set_ylabel("Accuracy")

    ax.set_xlabel("Arquitectura")

    ax.set_ylim(0, 1)

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        RESULTADOS_DIR / "comparacion_modelos.png",
        dpi=200
    )

    plt.close()


# ============================================================
# 10. PROGRAMA PRINCIPAL
# ============================================================

def main():

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = cargar_dataset()

    resultados = []

    # Crear condiciones una sola vez.
    pruebas = {}

    for condicion in CONDICIONES:

        pruebas[condicion] = aplicar_iluminacion(
            X_test,
            condicion
        )

    # Evaluar cada arquitectura.
    for nombre in MODELOS:

        modelo, preprocess = cargar_modelo(
            nombre
        )

        inicio = time.perf_counter()

        print("Extrayendo caracteristicas de entrenamiento...")

        features_train = extraer_caracteristicas(
            modelo,
            preprocess,
            X_train
        )

        print("Extrayendo caracteristicas de validacion...")

        features_val = extraer_caracteristicas(
            modelo,
            preprocess,
            X_val
        )

        np.save(
            RESULTADOS_DIR / f"{nombre}_train.npy",
            features_train
        )

        np.save(
            RESULTADOS_DIR / f"{nombre}_val.npy",
            features_val
        )

        clasificador = entrenar_clasificador(
            features_train,
            y_train
        )

        accuracy_val, _ = evaluar_modelo(
            clasificador,
            features_val,
            y_val
        )

        print(
            f"Accuracy validacion: {accuracy_val:.4f}"
        )

        for condicion in CONDICIONES:

            print(
                f"\nEvaluando {nombre} - {condicion}"
            )

            features_test = extraer_caracteristicas(
                modelo,
                preprocess,
                pruebas[condicion]
            )

            accuracy, predicciones = evaluar_modelo(
                clasificador,
                features_test,
                y_test
            )

            print(
                f"Accuracy: {accuracy:.4f}"
            )

            resultados.append({
                "Modelo": nombre,
                "Condicion": condicion,
                "Accuracy": accuracy,
                "Parametros": modelo.count_params()
            })

            guardar_matriz_confusion(
                y_test,
                predicciones,
                nombre,
                condicion
            )

            reporte = classification_report(
                y_test,
                predicciones,
                labels=np.arange(NUM_CLASSES),
                zero_division=0
            )

            ruta_reporte = RESULTADOS_DIR / (
                f"reporte_{nombre}_{condicion}.txt"
            )

            ruta_reporte.write_text(
                reporte,
                encoding="utf-8"
            )

            del features_test

        tiempo = time.perf_counter() - inicio

        print(
            f"\nTiempo total {nombre}: {tiempo:.2f} s"
        )

        del modelo
        del clasificador
        del features_train
        del features_val

        tf.keras.backend.clear_session()
        gc.collect()

    # Guardar resultados.
    df = pd.DataFrame(resultados)

    df.to_csv(
        RESULTADOS_DIR / "resultados.csv",
        index=False
    )

    graficar_comparacion(df)

    print("\nRESULTADOS FINALES")

    print(
        df.pivot(
            index="Modelo",
            columns="Condicion",
            values="Accuracy"
        ).round(4)
    )

    print("\nActividad finalizada.")


if __name__ == "__main__":
    main()