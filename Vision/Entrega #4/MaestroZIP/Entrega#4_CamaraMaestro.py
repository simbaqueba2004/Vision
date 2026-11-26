# ==========================================
# 1. IMPORTAR LIBRERÍAS
# ==========================================

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras
from autogluon.tabular import TabularPredictor


# ==========================================
# 2. CONFIGURACIÓN
# ==========================================

PREDICTOR_PATH = r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Entrega #4\AutogluonModels\ag-20261126_074733"

IMG_SIZE = (256, 256)

CLASSES = [
    "Common_Rust",
    "Corn_Blight",
    "Healthy",
    "Gray_Leaf_Spot"
]


# ==========================================
# 3. CARGAR EFFICIENTNETB0
# ==========================================

base_model = keras.applications.EfficientNetB0(
    input_shape=(256, 256, 3),
    include_top=False,
    weights="imagenet",
    pooling="avg"
)

base_model.trainable = False

print("EfficientNetB0 cargado correctamente.")


# ==========================================
# 4. CARGAR AUTOGLUON
# ==========================================

predictor = TabularPredictor.load(PREDICTOR_PATH)

print("AutoGluon cargado correctamente.")


# ==========================================
# 5. ACTIVAR CÁMARA
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("No se pudo activar la cámara.")

print("Cámara activa. Presiona Q para salir.")


# ==========================================
# 6. PROCESAMIENTO EN TIEMPO REAL
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("No se pudo capturar la imagen.")
        break

    # Convertir de BGR a RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Redimensionar
    image_resized = cv2.resize(image, IMG_SIZE)

    # Crear lote de una imagen
    image_array = np.expand_dims(
        image_resized.astype(np.float32),
        axis=0
    )

    # Extraer características
    features = base_model(
        image_array,
        training=False
    ).numpy()

    # Crear DataFrame
    feature_columns = [
        f"f_{i}" for i in range(1280)
    ]

    df_features = pd.DataFrame(
        features,
        columns=feature_columns
    )

    # Clasificar con AutoGluon
    prediction = predictor.predict(df_features)[0]

    # Obtener probabilidades
    probabilities = predictor.predict_proba(df_features)

    confidence = probabilities.iloc[0][prediction] * 100

    # Mostrar resultado
    text = f"{prediction}: {confidence:.2f}%"

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Deteccion de enfermedades del maiz",
        frame
    )

    # Salir al presionar Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ==========================================
# 7. CERRAR CÁMARA
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("Sistema finalizado.")