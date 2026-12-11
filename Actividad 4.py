import cv2
from matplotlib import image
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
import time
from tkinter import filedialog

from sympy import sift
from torch import le






#cargar imagenes izquierda y derecha


root = tk.Tk()
root.withdraw()

ruta_imagen_izquierda = filedialog.askopenfilename(
    title="Selecciona la imagen izquierda",
    filetypes=[
        ("Imágenes", "*.jpg *.jpeg *.png *.bmp")
    ]
)


ruta_imagen_derecha = filedialog.askopenfilename(
    title="Selecciona la imagen derecha",
    filetypes=[
        ("Imágenes", "*.jpg *.jpeg *.png *.bmp")
    ]
)


left = cv2.imread(ruta_imagen_izquierda, cv2.IMREAD_COLOR_RGB)
right = cv2.imread(ruta_imagen_derecha, cv2.IMREAD_COLOR_RGB)
gray_left = cv2.imread(ruta_imagen_izquierda, cv2.IMREAD_GRAYSCALE)  #convertir a escala de grises   
gray_right = cv2.imread(ruta_imagen_derecha, cv2.IMREAD_GRAYSCALE)   # convertir a escala de grises

# crear condiciones de iluminacion 

def ajustar_iluminacion(img, alpha, beta):
    """
    Ajusta la iluminación de una imagen.
    
    Parámetros:
    - img: Imagen de entrada.
    - alpha: Factor de escala (contraste).
    - beta: Valor agregado (brillo).
    
    Retorna:
    - Imagen con iluminación ajustada.
    """
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

atardecer_left = ajustar_iluminacion(left, 0.7, -20)
atardecer_right = ajustar_iluminacion(right, 0.7, -20)

noche_left = ajustar_iluminacion(left, 0.4, -50)
noche_right = ajustar_iluminacion(right, 0.4, -50)

def rotar_imagen(img, angulo):

    h, w = img.shape[:2]

    centro = (w//2, h//2)

    M = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0
    )

    return cv2.warpAffine(
        img,
        M,
        (w, h)
    )


def escalar_imagen(img, escala):

    return cv2.resize(
        img,
        None,
        fx=escala,
        fy=escala
    )



original_left_rotada = rotar_imagen(left, 32)
original_right_rotada = rotar_imagen(right, 32)
atardecer_left_rotada = rotar_imagen(atardecer_left, 32)
atardecer_right_rotada = rotar_imagen(atardecer_right, 32)  
noche_left_rotada = rotar_imagen(noche_left, 32)
noche_right_rotada = rotar_imagen(noche_right, 32)

original_left_escalada = escalar_imagen(left, 0.5)
original_right_escalada = escalar_imagen(right, 0.5)        
atardecer_left_escalada = escalar_imagen(atardecer_left, 0.5)
atardecer_right_escalada = escalar_imagen(atardecer_right, 0.5)
noche_left_escalada = escalar_imagen(noche_left, 0.5)
noche_right_escalada = escalar_imagen(noche_right, 0.5)

# sift detector

def evaluar_descriptor(img_left, img_right, detector, norma, nombre):

   
    sift = cv2.SIFT_create()
    orb = cv2.ORB_create(nfeatures=2000)

    
    inicio = time.time()
    if detector == "sift":
        kp1, des1 = sift.detectAndCompute(img_left, None)
        kp2, des2 = sift.detectAndCompute(img_right, None)
    elif detector == "orb":
        kp1, des1 = orb.detectAndCompute(img_left, None)
        kp2, des2 = orb.detectAndCompute(img_right, None)

    fin = time.time()

    tiempo_ms = (fin - inicio) * 1000

    bf = cv2.BFMatcher(norma)
    matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []



    for m,n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)


            repeatability = (
        len(good_matches)
        / min(len(kp1), len(kp2))
    ) * 100




    pts_left = np.float32(
        [kp1[m.queryIdx].pt for m in good_matches]
    ).reshape(-1,1,2)

    pts_right = np.float32(
        [kp2[m.trainIdx].pt for m in good_matches]
    ).reshape(-1,1,2)

    if len(good_matches) >= 4:

        H, mask = cv2.findHomography(
            pts_left,
            pts_right,
            cv2.RANSAC,
            5.0
        )

        inliers = np.sum(mask)

    else:

        inliers = 0



    good_matches = sorted(
        good_matches,
        key=lambda x: x.distance
        )

    inlier_ratio = (
    inliers /
    len(good_matches)
      ) * 100
    
    img_matches = cv2.drawMatches(
        img_left,
        kp1,
        img_right,
        kp2,
        good_matches[:50],  # Mostrar los mejores martches
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imwrite(
        f"{nombre}.png",
        img_matches
    )

    print(f"\n--- {nombre} ---")
    print("Keypoints izquierda:", len(kp1))
    print("Keypoints derecha:", len(kp2))
    print("Matches:", len(good_matches))
    print("Inliers:", inliers)
    print(f"Repeatability: {repeatability:.2f}%")
    print(f"Tiempo: {tiempo_ms:.2f} ms")
    print(f"Inlier Ratio: {inlier_ratio:.2f}%")

    plt.figure(figsize=(15,8))
    plt.imshow(
    cv2.cvtColor(
        img_matches,
        cv2.COLOR_BGR2RGB
    )
)
    plt.title(f"{detector} - {nombre}")
    plt.axis("off")
    plt.show()


evaluar_descriptor(gray_left, gray_right, "sift", cv2.NORM_L2, "Imagenes Originales -SIFT")
evaluar_descriptor(atardecer_left, atardecer_right, "sift", cv2.NORM_L2, "Imagenes Atardecer -SIFT")
evaluar_descriptor(noche_left, noche_right, "sift", cv2.NORM_L2, "Imagenes Noche -SIFT")
evaluar_descriptor(original_left_rotada, original_right_rotada, "sift", cv2.NORM_L2, "Imagenes Originales Rotadas -SIFT")
evaluar_descriptor(atardecer_left_rotada, atardecer_right_rotada, "sift", cv2.NORM_L2, "Imagenes Atardecer Rotadas -SIFT")
evaluar_descriptor(noche_left_rotada, noche_right_rotada, "sift", cv2.NORM_L2, "Imagenes Noche Rotadas -SIFT")
evaluar_descriptor(original_left_escalada, original_right_escalada, "sift", cv2.NORM_L2, "Imagenes Originales Escaladas -SIFT")
evaluar_descriptor(atardecer_left_escalada, atardecer_right_escalada, "sift", cv2.NORM_L2, "Imagenes Atardecer Escaladas -SIFT")
evaluar_descriptor(noche_left_escalada, noche_right_escalada, "sift", cv2.NORM_L2, "Imagenes Noche Escaladas -SIFT")

evaluar_descriptor(gray_left, gray_right, "orb", cv2.NORM_L2, "Imagenes Originales -ORB")
evaluar_descriptor(atardecer_left, atardecer_right, "orb", cv2.NORM_L2, "Imagenes Atardecer -ORB")
evaluar_descriptor(noche_left, noche_right, "orb", cv2.NORM_L2, "Imagenes Noche -ORB")
evaluar_descriptor(original_left_rotada, original_right_rotada, "orb", cv2.NORM_L2, "Imagenes Originales Rotadas -ORB")
evaluar_descriptor(atardecer_left_rotada, atardecer_right_rotada, "orb", cv2.NORM_L2, "Imagenes Atardecer Rotadas -ORB")
evaluar_descriptor(noche_left_rotada, noche_right_rotada, "orb", cv2.NORM_L2, "Imagenes Noche Rotadas -ORB")
evaluar_descriptor(original_left_escalada, original_right_escalada, "orb", cv2.NORM_L2, "Imagenes Originales Escaladas -ORB")
evaluar_descriptor(atardecer_left_escalada, atardecer_right_escalada, "orb", cv2.NORM_L2, "Imagenes Atardecer Escaladas -ORB")
evaluar_descriptor(noche_left_escalada, noche_right_escalada, "orb", cv2.NORM_L2, "Imagenes Noche Escaladas -ORB")
