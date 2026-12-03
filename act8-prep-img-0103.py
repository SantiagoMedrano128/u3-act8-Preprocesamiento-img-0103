from pathlib import Path
import cv2
import numpy as np

# Santiago Medrano Segundo NC 0103
print("Santiago Medrano Segundo NC 0103")


def mostrar_paso(titulo, imagen):
    """Muestra una imagen en ventana esperando una tecla o el cierre de la ventana."""
    cv2.imshow(titulo, imagen)
    try:
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key != 255 or cv2.getWindowProperty(titulo, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        print(f"\nEjecución interrumpida en '{titulo}'.")
    finally:
        if cv2.getWindowProperty(titulo, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.destroyWindow(titulo)


def enderezar_por_ojos(imagen, ojos):
    """Alinea la imagen según la inclinación entre dos ojos detectados."""
    if len(ojos) < 2:
        return imagen.copy()

    ojos_ordenados = sorted(ojos, key=lambda o: o[0])
    ojo_izq, ojo_der = ojos_ordenados[0], ojos_ordenados[1]

    centro_izq = (ojo_izq[0] + ojo_izq[2] / 2.0, ojo_izq[1] + ojo_izq[3] / 2.0)
    centro_der = (ojo_der[0] + ojo_der[2] / 2.0, ojo_der[1] + ojo_der[3] / 2.0)

    dx = centro_der[0] - centro_izq[0]
    dy = centro_der[1] - centro_izq[1]
    angulo = np.degrees(np.arctan2(dy, dx))

    alto, ancho = imagen.shape[:2]
    matriz = cv2.getRotationMatrix2D(centro_izq, angulo, 1.0)
    return cv2.warpAffine(imagen, matriz, (ancho, alto), flags=cv2.INTER_CUBIC)


def main():
    base_dir = Path(__file__).resolve().parent
    ruta_imagen = base_dir / "imagen original" / "juan gabriel.jpg"

    # 1. Carga de imagen original
    img_original = cv2.imread(str(ruta_imagen))
    if img_original is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen en: {ruta_imagen}")

    mostrar_paso("1 - Original 0103", img_original)

    # Canal verde (RGB)
    canal_verde = img_original[:, :, 1]
    img_rgb_verde = np.zeros_like(img_original)
    img_rgb_verde[:, :, 1] = canal_verde
    mostrar_paso("Canal verde (RGB) 0103", img_rgb_verde)

    # 2. Escala de grises
    img_gris = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
    mostrar_paso("2 - Escala de grises 0103", img_gris)

    # Cargar clasificadores Haar
    cascades_dir = Path(cv2.data.haarcascades)
    face_cascade = cv2.CascadeClassifier(str(cascades_dir / "haarcascade_frontalface_default.xml"))
    eye_cascade = cv2.CascadeClassifier(str(cascades_dir / "haarcascade_eye.xml"))

    # 3. Detección de rostro y ojos
    rostros = face_cascade.detectMultiScale(
        img_gris,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    if len(rostros) == 0:
        raise ValueError("No se detectó ningún rostro en la imagen.")

    x, y, w, h = max(rostros, key=lambda r: r[2] * r[3])
    roi_gris = img_gris[y : y + h, x : x + w]

    ojos_rel = eye_cascade.detectMultiScale(
        roi_gris,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(15, 15),
    )
    ojos_abs = [(x + ox, y + oy, ow, oh) for (ox, oy, ow, oh) in ojos_rel]

    img_deteccion = img_original.copy()
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for (ox, oy, ow, oh) in ojos_abs:
        cv2.rectangle(img_deteccion, (ox, oy), (ox + ow, oy + oh), (255, 0, 0), 2)

    mostrar_paso("3 - Deteccion rostro y ojos 0103", img_deteccion)

    # 4. Enderezar imagen
    img_alineada = enderezar_por_ojos(img_original, ojos_abs)
    mostrar_paso("4 - Alineada 0103", img_alineada)

    # 5. Recorte de la cara
    alto_img, ancho_img = img_alineada.shape[:2]
    margen = int(0.15 * max(w, h))
    x1 = max(0, x - margen)
    y1 = max(0, y - margen)
    x2 = min(ancho_img, x + w + margen)
    y2 = min(alto_img, y + h + margen)

    rostro_recortado = img_alineada[y1:y2, x1:x2]
    mostrar_paso("5 - Rostro recortado 0103", rostro_recortado)

    # 6. Redimensionamiento y normalización
    rostro_redimensionado = cv2.resize(rostro_recortado, (224, 224), interpolation=cv2.INTER_AREA)
    mostrar_paso("6 - Redimensionada 224x224 0103", rostro_redimensionado)

    rostro_rgb = cv2.cvtColor(rostro_redimensionado, cv2.COLOR_BGR2RGB).astype(np.float32)
    rostro_normalizado = rostro_rgb / 255.0

    print("Shape final:", rostro_normalizado.shape)
    print(f"Rango normalizado: [{rostro_normalizado.min():.4f}, {rostro_normalizado.max():.4f}]")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    print("Santiago Medrano Segundo NC 0103")