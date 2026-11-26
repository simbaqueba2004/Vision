
# ============================================================
# CLASIFICACION DE ENFERMEDADES DEL MAIZ CON CAMARA ACTIVA
# MODELO: CNN ESTUDIANTE DESTILADA
# ============================================================

import cv2
import numpy as np
import tensorflow as tf
import time

# ============================================================
# 1. CONFIGURACION
# ============================================================

RUTA_MODELO = (
    r"C:\Users\espar\Documents\Proyecto\Vision\Vision"
    r"\Entrega #4\alumno_cnn.keras"
)

CLASSES = [
    "Common_Rust",
    "Corn_Blight",
    "Gray_Leaf_Spot",
    "Healthy"
]

TAMANO_IMAGEN = (256, 256)

# ============================================================
# 2. CARGAR MODELO
# ============================================================

print("Cargando estudiante CNN...")

modelo = tf.keras.models.load_model(
    RUTA_MODELO,
    compile=False
)

print("Modelo cargado correctamente.")
print("Parametros:", modelo.count_params())

# ============================================================
# 3. PREPROCESAMIENTO
# ============================================================

def preparar_imagen(frame):

    # OpenCV trabaja en BGR.
    # El modelo fue entrenado con RGB.
    imagen = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    imagen = cv2.resize(
        imagen,
        TAMANO_IMAGEN
    )

    imagen = imagen.astype(np.float32)

    imagen = np.expand_dims(
        imagen,
        axis=0
    )

    return imagen

# ============================================================
# 4. PREDICCION
# ============================================================

def predecir(frame):

    imagen = preparar_imagen(frame)

    salida = modelo(
        imagen,
        training=False
    ).numpy()[0]

    # El estudiante entrega logits.
    # Softmax convierte logits en probabilidades.
    probabilidades = tf.nn.softmax(
        salida
    ).numpy()

    indice = np.argmax(probabilidades)

    clase = CLASSES[indice]

    confianza = probabilidades[indice] * 100

    return clase, confianza, probabilidades

# ============================================================
# 5. ACTIVAR CAMARA
# ============================================================

camara = cv2.VideoCapture(0)

if not camara.isOpened():
    raise RuntimeError(
        "No se pudo activar la camara. "
        "Verifica que este conectada y disponible."
    )

print("\nCamara activa.")
print("Presiona Q para salir.")

# ============================================================
# 6. BUCLE DE PREDICCION EN TIEMPO REAL
# ============================================================

tiempo_anterior = time.perf_counter()

while True:

    correcto, frame = camara.read()

    if not correcto:
        print("No se pudo capturar imagen.")
        break

    inicio = time.perf_counter()

    clase, confianza, probabilidades = predecir(frame)

    fin = time.perf_counter()

    tiempo_inferencia = (fin - inicio) * 1000

    fps = 1000 / tiempo_inferencia if tiempo_inferencia > 0 else 0

    # --------------------------------------------------------
    # MOSTRAR RESULTADOS
    # --------------------------------------------------------

    texto_clase = f"Clase: {clase}"
    texto_confianza = f"Confianza: {confianza:.2f}%"
    texto_tiempo = f"Inferencia: {tiempo_inferencia:.2f} ms"

    cv2.putText(
        frame,
        texto_clase,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        texto_confianza,
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        texto_tiempo,
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # Mostrar probabilidades por clase
    for i, nombre in enumerate(CLASSES):

        texto = (
            f"{nombre}: "
            f"{probabilidades[i] * 100:.1f}%"
        )

        cv2.putText(
            frame,
            texto,
            (20, 190 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

    cv2.imshow(
        "ESTUDIANTE CNN - DETECCION EN TIEMPO REAL",
        frame
    )

    # Salir con Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================================================
# 7. LIBERAR RECURSOS
# ============================================================

camara.release()
cv2.destroyAllWindows()

print("Camara desactivada.")
