import cv2
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
import time
import csv

from tkinter import filedialog
from pathlib import Path


# ==================================================
# 1. SELECCIONAR CARPETA DEL DATASET
# ==================================================

root = tk.Tk()
root.withdraw()

ruta_dataset = filedialog.askdirectory(
    title="Selecciona la carpeta de imagenes estereo"
)

if not ruta_dataset:
    raise SystemExit("No se selecciono carpeta")

ruta_dataset = Path(ruta_dataset)


# ==================================================
# 2. SELECCIONAR CLASIFICADOR HAAR
# ==================================================

ruta_cascada = filedialog.askopenfilename(
    title="Selecciona el clasificador XML",
    filetypes=[("Clasificador XML", "*.xml")]
)

root.destroy()

if not ruta_cascada:
    raise SystemExit("No se selecciono clasificador")

cascade = cv2.CascadeClassifier(ruta_cascada)

if cascade.empty():
    raise ValueError("Error al cargar el clasificador Haar")


# ==================================================
# 3. INICIALIZAR HOG
# ==================================================

hog = cv2.HOGDescriptor()

hog.setSVMDetector(
    cv2.HOGDescriptor_getDefaultPeopleDetector()
)


# ==================================================
# 4. BUSCAR PARES ESTEREO
# ==================================================

def buscar_pares_estereo(carpeta):

    extensiones = {".png", ".jpg", ".jpeg", ".bmp"}

    archivos = [
        archivo
        for archivo in carpeta.iterdir()
        if archivo.is_file()
        and archivo.suffix.lower() in extensiones
    ]

    izquierdas = {}
    derechas = {}

    for archivo in archivos:

        nombre = archivo.stem

        if nombre.endswith("_10"):

            identificador = nombre[:-3]

            izquierdas[identificador] = archivo

        elif nombre.endswith("_11"):

            identificador = nombre[:-3]

            derechas[identificador] = archivo

    pares = []

    for identificador in sorted(izquierdas):

        if identificador in derechas:

            pares.append((
                identificador,
                izquierdas[identificador],
                derechas[identificador]
            ))

        else:
            print(
                f"Advertencia: falta imagen derecha "
                f"para {identificador}"
            )

    for identificador in sorted(derechas):

        if identificador not in izquierdas:

            print(
                f"Advertencia: falta imagen izquierda "
                f"para {identificador}"
            )

    return pares


pares_estereo = buscar_pares_estereo(ruta_dataset)

print(f"\nPares estereo encontrados: {len(pares_estereo)}")

if not pares_estereo:
    raise SystemExit("No se encontraron pares estereo")


# ==================================================
# 5. AJUSTAR ILUMINACION
# ==================================================

def ajustar_iluminacion(img, alpha, beta):

    resultado = (
        img.astype(np.float32) * alpha + beta
    )

    return np.clip(
        resultado,
        0,
        255
    ).astype(np.uint8)


# ==================================================
# 6. APLICAR CLAHE
# ==================================================

def aplicar_clahe(img):

    lab = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l_clahe = clahe.apply(l)

    lab_clahe = cv2.merge(
        (l_clahe, a, b)
    )

    resultado = cv2.cvtColor(
        lab_clahe,
        cv2.COLOR_LAB2BGR
    )

    return resultado


# ==================================================
# 7. DETECTAR VEHICULOS
# ==================================================

def detectar_vehiculos(img):

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    inicio = time.perf_counter()

    vehiculos = cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=4,
        minSize=(30, 30)
    )

    tiempo_ms = (
        time.perf_counter() - inicio
    ) * 1000

    return vehiculos, tiempo_ms


# ==================================================
# 8. DETECTAR PEATONES
# ==================================================

def detectar_peatones(img):

    inicio = time.perf_counter()

    peatones, pesos = hog.detectMultiScale(
        img,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05
    )

    tiempo_ms = (
        time.perf_counter() - inicio
    ) * 1000

    return peatones, tiempo_ms


# ==================================================
# 9. DIBUJAR DETECCIONES
# ==================================================

def dibujar_detecciones(img, cajas, color):

    resultado = img.copy()

    for (x, y, w, h) in cajas:

        cv2.rectangle(
            resultado,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

    return resultado


# ==================================================
# 10. CONFIGURAR CONDICIONES
# ==================================================

condiciones = {
    "Dia": (1.0, 0),
    "Atardecer": (0.7, -20),
    "Noche": (0.4, -50)
}


# ==================================================
# 11. CREAR CARPETA DE RESULTADOS
# ==================================================

carpeta_resultados = (
    ruta_dataset.parent / "Resultados_Actividad5"
)

carpeta_resultados.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 12. PROCESAR TODOS LOS PARES ESTEREO
# ==================================================

resultados = []

total_pares = len(pares_estereo)

for indice, (identificador, ruta_izq, ruta_der) in enumerate(
    pares_estereo,
    start=1
):

    print(
        f"\nProcesando par {indice}/{total_pares}: "
        f"{identificador}"
    )

    # Cargar imagenes
    left = cv2.imread(str(ruta_izq))
    right = cv2.imread(str(ruta_der))

    if left is None or right is None:

        print(
            f"Error al cargar par {identificador}"
        )

        continue

    imagenes = {
        "Izquierda": left,
        "Derecha": right
    }

    # Evaluar condiciones de iluminacion
    for condicion, (alpha, beta) in condiciones.items():

        for lado, imagen in imagenes.items():

            # Modificar iluminacion
            img = ajustar_iluminacion(
                imagen,
                alpha,
                beta
            )

            # Comparar original y CLAHE
            versiones = {
                "Original": img,
                "CLAHE": aplicar_clahe(img)
            }

            for procesamiento, imagen_procesada in versiones.items():

                # Detectar vehiculos
                vehiculos, tiempo_haar = detectar_vehiculos(
                    imagen_procesada
                )

                # Detectar peatones
                peatones, tiempo_hog = detectar_peatones(
                    imagen_procesada
                )

                # Dibujar vehiculos en verde
                resultado = dibujar_detecciones(
                    imagen_procesada,
                    vehiculos,
                    (0, 255, 0)
                )

                # Dibujar peatones en rojo
                resultado = dibujar_detecciones(
                    resultado,
                    peatones,
                    (0, 0, 255)
                )

                # Nombre de imagen
                nombre = (
                    f"{identificador}_"
                    f"{lado}_"
                    f"{condicion}_"
                    f"{procesamiento}.png"
                )

                # Guardar imagen
                ruta_salida = carpeta_resultados / nombre

                cv2.imwrite(
                    str(ruta_salida),
                    resultado
                )

                # Guardar resultados numericos
                resultados.append({

                    "Imagen": identificador,

                    "Lado": lado,

                    "Condicion": condicion,

                    "Procesamiento": procesamiento,

                    "Vehiculos": len(vehiculos),

                    "Peatones": len(peatones),

                    "Tiempo_Haar_ms": round(
                        tiempo_haar, 3
                    ),

                    "Tiempo_HOG_ms": round(
                        tiempo_hog, 3
                    ),

                    "Tiempo_Total_Deteccion_ms": round(
                        tiempo_haar + tiempo_hog,
                        3
                    )

                })

                print(
                    f"{lado} | "
                    f"{condicion} | "
                    f"{procesamiento} | "
                    f"Vehiculos: {len(vehiculos)} | "
                    f"Peatones: {len(peatones)}"
                )


# ==================================================
# 13. EXPORTAR RESULTADOS CSV
# ==================================================

ruta_csv = carpeta_resultados / "Resultados_Deteccion.csv"

if resultados:

    with open(
        ruta_csv,
        mode="w",
        newline="",
        encoding="utf-8-sig"
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=resultados[0].keys()
        )

        escritor.writeheader()

        escritor.writerows(resultados)

    print("\nResultados CSV guardados correctamente")


# ==================================================
# 14. RESUMEN FINAL
# ==================================================

print("\n====================================")
print("       RESUMEN ACTIVIDAD 5")
print("====================================")

print(f"Pares encontrados: {total_pares}")

print(f"Evaluaciones realizadas: {len(resultados)}")

print(f"Carpeta de resultados: {carpeta_resultados}")

print("====================================")