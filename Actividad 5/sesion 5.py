import cv2
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
import time

from tkinter import filedialog
from pathlib import Path


# ==================================================
# 1. CARGAR IMAGENES
# ==================================================

root = tk.Tk()
root.withdraw()

ruta_izquierda = filedialog.askopenfilename(
    title="Selecciona la imagen izquierda",
    filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp")]
)

ruta_derecha = filedialog.askopenfilename(
    title="Selecciona la imagen derecha",
    filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp")]
)

root.destroy()

if not ruta_izquierda or not ruta_derecha:
    raise SystemExit("Selecci*n de imagenes cancelada")

left = cv2.imread(ruta_izquierda)
right = cv2.imread(ruta_derecha)

if left is None or right is None:
    raise ValueError("No fue posible cargar las imagenes")

def guardar_imagen(img, condicion, lado, procesamiento):

    # Crear carpeta de resultados
    carpeta = Path("Resultados_Actividad5")
    carpeta.mkdir(parents=True, exist_ok=True)

    # Generar nombre del archivo
    nombre = f"{condicion}_{lado}_{procesamiento}.png"

    # Construir ruta
    ruta = carpeta / nombre

    # Guardar imagen
    cv2.imwrite(str(ruta), img)

    print(f"Imagen guardada: {ruta}")

# =================*================================
#*2. AJUSTAR ILUMINACION
# Reutilizado de Actividad 4
# ===============*==================================*
def ajustar_iluminacion(img, alpha, beta):

    # Evitar el valor ab*oluto de convertScaleAbs,
    # qu* puede invertir intensidades oscur*s.
    resultado = img.astype(np.float32) * alpha + beta

    return np.clip(resultado, 0, 255).astype(np.uint8)


# ======================*===========================
# 3. GENERAR CONDICIONES
# ==================================================

condiciones = {
    "Dia": (1.0, 0),
    "Atardecer": (0.7, -20),
    "Noche": (0.4, -50)
}

def aplicar_clahe(img, clipLimit=2.0, tileGridSize=(8, 8)):

    # Convertir imagen BGR a LAB
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    # Separar canales
    l, a, b = cv2.split(lab)

    # Crear objeto CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=clipLimit,
        tileGridSize=tileGridSize
    )

    # Aplicar CLAHE al canal de luminosidad
    l_clahe = clahe.apply(l)

    # Reconstruir imagen LAB
    lab_clahe = cv2.merge((l_clahe, a, b))

    # Convertir nuevamente a BGR
    resultado = cv2.cvtColor(
        lab_clahe,
        cv2.COLOR_LAB2BGR
    )

    return resultado

# ==================================================
# 4. INICIALIZAR DETECTORES
# ==================================================

# Seleccionar XML entrenado para detectar vehiculos

ruta_cascada = filedialog.askopenfilename(
    title="Selecciona cascada XML de vehiculos",
    filetypes=[("Clasificador XML", "*.xml")]
)

if not ruta_cascada:
    raise SystemExit("No se selecciono cascada")

cascade = cv2.CascadeClassifier(ruta_cascada)

if cascade.empty():
    raise ValueError("No se pudo cargar el clasificador")


# Detector HOG para peatones

hog = cv2.HOGDescriptor()

hog.setSVMDetector(
    cv2.HOGDescriptor_getDefaultPeopleDetector()
)


# ==================================================
# 5. DETECTAR VEHICULOS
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
        minNeighbors=4, #4 
        minSize=(30, 30)  # 30,30
    )

    tiempo_ms = (
        time.perf_counter() - inicio
    ) * 1000

    return vehiculos, tiempo_ms


# ==================================================
# 6. DETECTAR PEATONES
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
# 7. DIBUJAR DETECCIONES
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
# 8. EVALUAR DETECTORES
# ==================================================

resultados = []

salida = Path("Resultados_Actividad5")
salida.mkdir(exist_ok=True)

imagenes = {
    "Izquierda": left,
    "Derecha": right
}

for condicion, (alpha, beta) in condiciones.items():

    for lado, imagen in imagenes.items():

        img = ajustar_iluminacion(
            imagen,
            alpha,
            beta
        )


                # 2. Aplicar CLAHE
        img_clahe = aplicar_clahe(
            img,
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        # Deteccion de vehiculos

        vehiculos, tiempo_haar = detectar_vehiculos(img_clahe)

        # Deteccion de peatones

        peatones, tiempo_hog = detectar_peatones(img_clahe)

        # Guardar resultados numericos

        resultados.append({
            "Condicion": condicion,
            "Imagen": lado,
            "Metodo": "Cascada",
            "Detecciones": len(vehiculos),
            "Tiempo_ms": tiempo_haar
        })

        resultados.append({
            "Condicion": condicion,
            "Imagen": lado,
            "Metodo": "HOG",
            "Detecciones": len(peatones),
            "Tiempo_ms": tiempo_hog
        })

        # Dibujar bounding boxes

        resultado = dibujar_detecciones(
            img_clahe,
            vehiculos,
            (0, 255, 0)
        )

        resultado = dibujar_detecciones(
            resultado,
            peatones,
            (0, 0, 255)
        )

        nombre = f"{condicion}_{lado}.png"

        cv2.imwrite(
            str(salida / nombre),
            resultado
        )

                    # Guardar imagen con detecciones
        guardar_imagen(
                resultado,
                condicion,
                lado,
                f"{condicion} - {lado}"
            )

        # Mostrar resultados

        plt.figure(figsize=(12, 6))

        plt.imshow(
            cv2.cvtColor(
                resultado,
                cv2.COLOR_BGR2RGB
            )
        )

        plt.title(
            f"{condicion} - {lado}\n"
            f"Vehiculos: {len(vehiculos)} | "
            f"Peatones: {len(peatones)}"
        )

        plt.axis("off")
        plt.show()


# ==================================================
# 9. MOSTRAR TABLA DE RESULTADOS
# ==================================================

print("\n===== RESULTADOS ACTIVIDAD 5 =====")

for r in resultados:

    print(
        f"{r['Condicion']:12} | "
        f"{r['Imagen']:10} | "
        f"{r['Metodo']:8} | "
        f"Detecciones: {r['Detecciones']:3} | "
        f"Tiempo: {r['Tiempo_ms']:.2f} ms"
    )