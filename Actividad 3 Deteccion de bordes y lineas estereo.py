import cv2
from matplotlib import image
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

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



def mostrar_imagenes(left, right, processed_image , title):
    plt.figure(figsize=(12,5))

    plt.subplot(1,3,1)
    plt.imshow(left, cmap='gray')
    plt.title("Left")

    plt.subplot(1,3,2)
    plt.imshow(right, cmap='gray')
    plt.title("Right")

    plt.subplot(1,3,3)
    plt.imshow(processed_image, cmap='gray')
    plt.title(title)

    plt.show()

print("ruta de imagen izquierda", ruta_imagen_izquierda)
print("ruta de imagen derecha", ruta_imagen_derecha)


left = cv2.imread(ruta_imagen_izquierda, cv2.IMREAD_COLOR_RGB)
right = cv2.imread(ruta_imagen_derecha, cv2.IMREAD_COLOR_RGB)
#left = cv2.imread(ruta_imagen_izquierda, cv2.IMREAD_GRAYSCALE)  #convertir a escala de grises   
#right = cv2.imread(ruta_imagen_derecha, cv2.IMREAD_GRAYSCALE)   # convertir a escala de grises


print("Imagen izquierda:", left.shape)
print("Imagen derecha:", right.shape)


left_filtered = cv2.GaussianBlur(left, (5, 5), 0)  #filtro gaussiano para reducir ruido
right_filtered = cv2.GaussianBlur(right, (5, 5), 0)  #filtro gaussiano para reducir ruido


#mostrar_imagenes(left_filtered, right_filtered, left_filtered, "Imagen izquierda filtrada")




def detect_lanes(img):

    # 1. Convertir a escala de grises
    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    # 2. Filtro Gaussiano para reducir ruido
    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # 3. Detector de bordes Canny
    edges = cv2.Canny(
        blur,
        threshold1=50,
        threshold2=150
    )

    height, width = edges.shape

    # 4. Región de interés
    polygon = np.array([[
        (int(0.10 * width), height),
        (int(0.45 * width), int(0.60 * height)),
        (int(0.55 * width), int(0.60 * height)),
        (int(0.80 * width), height) #inicial 0.80
    ]], dtype=np.int32)

    mask = np.zeros_like(edges)
    #crear una copia de la imagen para dibujar el polígono
    roi_overlay = img.copy()

    cv2.polylines(
    roi_overlay,
    polygon,
    isClosed=True,
    color=(0, 255, 0),
    thickness=3
    )
    cv2.fillPoly(
        mask,
        polygon,
        255
    )

    roi = cv2.bitwise_and(
        edges,
        mask
    )

    # 5. Transformada de Hough probabilística
    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=40,    #40 inicial
        minLineLength=30,
        maxLineGap=150  #80 inicial
    )

    num_lines = 0 if lines is None else len(lines)


    # Imagen donde se dibujarán las líneas detectadas
    output = img.copy()

    # 6. Procesar líneas detectadas
    if lines is not None:

        for line in lines:

            # Funciona independientemente de si
            # line tiene forma (4,) o (1,4)
            x1, y1, x2, y2 = np.asarray(line).reshape(-1)[:4]

            dx = x2 - x1
            dy = y2 - y1

            # Evitar división entre cero
            if dx == 0:
                continue

            slope = dy / dx

            # Eliminar líneas casi horizontales
            if abs(slope) < 0.4:
                continue

            # Dibujar línea aceptada
            cv2.line(
                output,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                4
            )

    return output, edges, roi , num_lines ,roi_overlay



detected_lanes_left, edges_left, roi_left, num_lines_left, roi_overlay_left = detect_lanes(left_filtered)
detected_lanes_right, edges_right, roi_right, num_lines_right, roi_overlay_right = detect_lanes(right_filtered)

print("Lineas izquierda:", num_lines_left)
print("Lineas derecha:", num_lines_right)


imagenes = [detected_lanes_left, edges_left, roi_left, detected_lanes_right, edges_right, roi_right, roi_overlay_left, roi_overlay_right]
titulos = ['Detected Lanes Left', 'Edges Left', 'ROI Left', 'Detected Lanes Right', 'Edges Right', 'ROI Right', 'ROI Overlay Left', 'ROI Overlay Right']

plt.figure(figsize=(12, 8))

for i in range(8):
    plt.subplot(2, 4, i + 1)   # 2 filas, 4 columnas
    plt.imshow(imagenes[i])
    plt.title(titulos[i])
    plt.axis('off')

plt.tight_layout()
plt.show()



left = cv2.imread(ruta_imagen_izquierda, cv2.IMREAD_COLOR_BGR)
right = cv2.imread(ruta_imagen_derecha, cv2.IMREAD_COLOR_BGR)

#Detector Harris


gray_left = cv2.cvtColor(left_filtered, cv2.COLOR_BGR2GRAY)
gray_right = cv2.cvtColor(right_filtered, cv2.COLOR_BGR2GRAY)




gray_left = cv2.cvtColor(left_filtered, cv2.COLOR_BGR2GRAY)

harris_left = cv2.cornerHarris(
    np.float32(gray_left),
    2,
    3,
    0.04
)

left_harris = left_filtered.copy()

left_harris[harris_left > 0.015 * harris_left.max()] = [0,0,255]

plt.imshow(cv2.cvtColor(left_harris, cv2.COLOR_BGR2RGB))
plt.title("Harris Corners Left")
plt.show()

harris_right = cv2.cornerHarris(
    np.float32(gray_right),
    2,
    3,
    0.04
)

right_harris = right_filtered.copy()

right_harris[harris_right > 0.015 * harris_right.max()] = [0,0,255]

plt.imshow(cv2.cvtColor(right_harris, cv2.COLOR_BGR2RGB))
plt.title("Harris Corners Right")
plt.show()

#Mostrar puntos HArris detectados en las imágenes izquierda y derecha
corners_left = np.sum(
    harris_left > 0.015 * harris_left.max()
)

corners_right = np.sum(
    harris_right > 0.015 * harris_right.max()
)

print("Corners izquierda:", corners_left)
print("Corners derecha:", corners_right)




orb = cv2.ORB_create()

kp1, des1 = orb.detectAndCompute(gray_left, None)
kp2, des2 = orb.detectAndCompute(gray_right, None)



bf = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=True
)

matches = bf.match(des1, des2)

matches = sorted(
    matches,
    key=lambda x: x.distance
)


img_matches = cv2.drawMatches(
    left_filtered,
    kp1,
    right_filtered,
    kp2,
    matches[:50],
    None,
    flags=2
)

plt.figure(figsize=(15,8))
plt.imshow(cv2.cvtColor(
    img_matches,
    cv2.COLOR_BGR2RGB
))
plt.title("Matches")
plt.show()



repeatability = (
    len(matches)
    / min(len(kp1), len(kp2))
) * 100

print(
    f"Repeatability = {repeatability:.2f}%"
)

print("\n===== RESULTADOS Imagen original =====")
print(f"Lineas Hough izquierda: {num_lines_left}")
print(f"Lineas Hough derecha: {num_lines_right}")
print(f"Corners izquierda: {corners_left}")
print(f"Corners derecha: {corners_right}")
print(f"Matches: {len(matches)}")
print(f"Repeatability: {repeatability:.2f}%")


######################################################################################################

#evaluar Hough y Harris con diferentes condiciones de iluminación

atardecer_left = cv2.convertScaleAbs(
    left,
    alpha=0.7,
    beta=-20
)
atardecer_right = cv2.convertScaleAbs(
    right,
    alpha=0.7,
    beta=-20
)




left_filtered = cv2.GaussianBlur(atardecer_left, (5, 5), 0)  #filtro gaussiano para reducir ruido
right_filtered = cv2.GaussianBlur(atardecer_right, (5, 5), 0)  #filtro gaussiano para reducir ruido

detected_lanes_left, edges_left, roi_left, num_lines_left, roi_overlay_left = detect_lanes(left_filtered)
detected_lanes_right, edges_right, roi_right, num_lines_right, roi_overlay_right = detect_lanes(right_filtered)

print("Lineas izquierda:", num_lines_left)
print("Lineas derecha:", num_lines_right)


imagenes = [detected_lanes_left, edges_left, roi_left, detected_lanes_right, edges_right, roi_right, roi_overlay_left, roi_overlay_right]
titulos = ['Detected Lanes Left', 'Edges Left', 'ROI Left', 'Detected Lanes Right', 'Edges Right', 'ROI Right', 'ROI Overlay Left', 'ROI Overlay Right']

plt.figure(figsize=(12, 8))

for i in range(8):
    plt.subplot(2, 4, i + 1)   # 2 filas, 4 columnas
    plt.imshow(imagenes[i])
    plt.title(titulos[i])
    plt.axis('off')

plt.tight_layout()
plt.show()

#Detector Harris


gray_left = cv2.cvtColor(left_filtered, cv2.COLOR_BGR2GRAY)
gray_right = cv2.cvtColor(right_filtered, cv2.COLOR_BGR2GRAY)


harris_left = cv2.cornerHarris(
    np.float32(gray_left),
    2,
    3,
    0.04
)

left_harris = left_filtered.copy()

left_harris[harris_left > 0.015 * harris_left.max()] = [0,0,255]

plt.imshow(cv2.cvtColor(left_harris, cv2.COLOR_BGR2RGB))
plt.title("Harris Corners Left")
plt.show()

harris_right = cv2.cornerHarris(
    np.float32(gray_right),
    2,
    3,
    0.04
)

right_harris = right_filtered.copy()

right_harris[harris_right > 0.015 * harris_right.max()] = [0,0,255]

plt.imshow(cv2.cvtColor(right_harris, cv2.COLOR_BGR2RGB))
plt.title("Harris Corners Right")
plt.show()

#Mostrar puntos HArris detectados en las imágenes izquierda y derecha
corners_left = np.sum(
    harris_left > 0.015 * harris_left.max()
)

corners_right = np.sum(
    harris_right > 0.015 * harris_right.max()
)

print("Corners izquierda:", corners_left)
print("Corners derecha:", corners_right)




orb = cv2.ORB_create()

kp1, des1 = orb.detectAndCompute(gray_left, None)
kp2, des2 = orb.detectAndCompute(gray_right, None)



bf = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=True
)

matches = bf.match(des1, des2)

matches = sorted(
    matches,
    key=lambda x: x.distance
)


img_matches = cv2.drawMatches(
    left_filtered,
    kp1,
    right_filtered,
    kp2,
    matches[:50],
    None,
    flags=2
)

plt.figure(figsize=(15,8))
plt.imshow(cv2.cvtColor(
    img_matches,
    cv2.COLOR_BGR2RGB
))
plt.title("Matches")
plt.show()



repeatability = (
    len(matches)
    / min(len(kp1), len(kp2))
) * 100

print(
    f"Repeatability = {repeatability:.2f}%"
)

print("\n===== RESULTADOS Imagen original =====")
print(f"Lineas Hough izquierda: {num_lines_left}")
print(f"Lineas Hough derecha: {num_lines_right}")
print(f"Corners izquierda: {corners_left}")
print(f"Corners derecha: {corners_right}")
print(f"Matches: {len(matches)}")
print(f"Repeatability: {repeatability:.2f}%")




##############################################################################################3

noche_left = cv2.convertScaleAbs(
    left,
    alpha=0.4,
    beta=-50
)
noche_right = cv2.convertScaleAbs(
    right,
    alpha=0.4,
    beta=-50
)


left_filtered = cv2.GaussianBlur(noche_left, (5, 5), 0)  #filtro gaussiano para reducir ruido
right_filtered = cv2.GaussianBlur(noche_right, (5, 5), 0)  #filtro gaussiano para reducir ruido

detected_lanes_left, edges_left, roi_left, num_lines_left, roi_overlay_left = detect_lanes(left_filtered)
detected_lanes_right, edges_right, roi_right, num_lines_right, roi_overlay_right = detect_lanes(right_filtered)

print("Lineas izquierda:", num_lines_left)
print("Lineas derecha:", num_lines_right)


imagenes = [detected_lanes_left, edges_left, roi_left, detected_lanes_right, edges_right, roi_right, roi_overlay_left, roi_overlay_right]
titulos = ['Detected Lanes Left', 'Edges Left', 'ROI Left', 'Detected Lanes Right', 'Edges Right', 'ROI Right', 'ROI Overlay Left', 'ROI Overlay Right']

plt.figure(figsize=(12, 8))

for i in range(8):
    plt.subplot(2, 4, i + 1)   # 2 filas, 4 columnas
    plt.imshow(imagenes[i])
    plt.title(titulos[i])
    plt.axis('off')

plt.tight_layout()
plt.show()


#Detector Harris


gray_left = cv2.cvtColor(left_filtered, cv2.COLOR_BGR2GRAY)
gray_right = cv2.cvtColor(right_filtered, cv2.COLOR_BGR2GRAY)


harris_left = cv2.cornerHarris(
    np.float32(gray_left),
    2,
    3,
    0.04
)

left_harris = left_filtered.copy()

left_harris[harris_left > 0.015 * harris_left.max()] = [0,0,255]

plt.imshow(cv2.cvtColor(left_harris, cv2.COLOR_BGR2RGB))
plt.title("Harris Corners Left")
plt.show()

harris_right = cv2.cornerHarris(
    np.float32(gray_right),
    2,
    3,
    0.04
)

right_harris = right_filtered.copy()

right_harris[harris_right > 0.015 * harris_right.max()] = [0,0,255]

plt.imshow(cv2.cvtColor(right_harris, cv2.COLOR_BGR2RGB))
plt.title("Harris Corners Right")
plt.show()

#Mostrar puntos HArris detectados en las imágenes izquierda y derecha
corners_left = np.sum(
    harris_left > 0.015 * harris_left.max()
)

corners_right = np.sum(
    harris_right > 0.015 * harris_right.max()
)

print("Corners izquierda:", corners_left)
print("Corners derecha:", corners_right)




orb = cv2.ORB_create()

kp1, des1 = orb.detectAndCompute(gray_left, None)
kp2, des2 = orb.detectAndCompute(gray_right, None)



bf = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=True
)

matches = bf.match(des1, des2)

matches = sorted(
    matches,
    key=lambda x: x.distance
)


img_matches = cv2.drawMatches(
    left_filtered,
    kp1,
    right_filtered,
    kp2,
    matches[:50],
    None,
    flags=2
)

plt.figure(figsize=(15,8))
plt.imshow(cv2.cvtColor(
    img_matches,
    cv2.COLOR_BGR2RGB
))
plt.title("Matches")
plt.show()



repeatability = (
    len(matches)
    / min(len(kp1), len(kp2))
) * 100

print(
    f"Repeatability = {repeatability:.2f}%"
)

print("\n===== RESULTADOS Imagen original =====")
print(f"Lineas Hough izquierda: {num_lines_left}")
print(f"Lineas Hough derecha: {num_lines_right}")
print(f"Corners izquierda: {corners_left}")
print(f"Corners derecha: {corners_right}")
print(f"Matches: {len(matches)}")
print(f"Repeatability: {repeatability:.2f}%")





