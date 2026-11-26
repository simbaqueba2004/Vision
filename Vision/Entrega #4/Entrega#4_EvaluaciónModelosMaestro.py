# ==========================================
# 1. IMPORTAR LIBRERÍAS
# ==========================================

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from autogluon.tabular import TabularPredictor

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 2. CONFIGURACIÓN
# ==========================================

TEST_DIR = r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Prueba #2\data\Test"

PREDICTOR_PATH = r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Entrega #4\AutogluonModels\ag-20261126_074733"

IMG_SIZE = (256, 256)
BATCH_SIZE = 32

CLASSES = [
    "Common_Rust",
    "Corn_Blight",
    "Healthy",
    "Gray_Leaf_Spot"
]

print("Configuración cargada correctamente.")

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
print("Cantidad de características:", base_model.output_shape[-1])

# ==========================================
# 4. CARGAR AUTOGLUON
# ==========================================

predictor = TabularPredictor.load(PREDICTOR_PATH)

print("Predictor cargado correctamente.")
print("Clases del modelo:", predictor.class_labels)

# ==========================================
# 5. CARGAR DATASET TEST
# ==========================================

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASSES,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Dataset Test cargado.")
print("Clases detectadas:", test_dataset.class_names)

# ==========================================
# 6. EXTRAER CARACTERÍSTICAS
# ==========================================

X_test_features = []
y_test = []

for images, labels in test_dataset:

    features = base_model(images, training=False)

    X_test_features.append(features.numpy())
    y_test.append(labels.numpy())

X_test_features = np.concatenate(X_test_features, axis=0)
y_test = np.concatenate(y_test, axis=0)

print("Extracción finalizada.")
print("Forma de características:", X_test_features.shape)
print("Cantidad de etiquetas:", len(y_test))

# ==========================================
# 7. PREPARAR DATAFRAME TEST
# ==========================================

feature_columns = [
    f"f_{i}" for i in range(1280)
]

df_test_features = pd.DataFrame(
    X_test_features,
    columns=feature_columns
)

y_test_names = [CLASSES[i] for i in y_test]

print("DataFrame de prueba:", df_test_features.shape)

# ==========================================
# 8. PREDICCIONES
# ==========================================

y_pred = predictor.predict(df_test_features)

print("Predicciones realizadas correctamente.")
print(y_pred.head())

# ==========================================
# 9. MÉTRICAS DE EVALUACIÓN
# ==========================================

accuracy = accuracy_score(y_test_names, y_pred)

print("\n===================================")
print("       RESULTADOS EN TEST")
print("===================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nReporte de clasificación:")

print(
    classification_report(
        y_test_names,
        y_pred,
        labels=CLASSES,
        target_names=CLASSES,
        zero_division=0
    )
)

# ==========================================
# 10. MATRIZ DE CONFUSIÓN
# ==========================================

cm = confusion_matrix(
    y_test_names,
    y_pred,
    labels=CLASSES
)

plt.figure(figsize=(9, 7))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Matriz de confusión - AutoGluon en Test")
plt.colorbar()

# Etiquetas de los ejes
plt.xticks(
    np.arange(len(CLASSES)),
    CLASSES,
    rotation=45,
    ha="right"
)

plt.yticks(
    np.arange(len(CLASSES)),
    CLASSES
)

# Mostrar cantidades dentro de cada celda
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        plt.text(
            j, i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="black"
        )

plt.xlabel("Predicción")
plt.ylabel("Etiqueta real")

plt.tight_layout()
plt.show()
# ==========================================
# 11. GUARDAR RESULTADOS
# ==========================================

df_results = pd.DataFrame({
    "Clase_real": y_test_names,
    "Clase_predicha": y_pred
})

OUTPUT_PATH = os.path.join(
    os.path.dirname(TEST_DIR),
    "Resultados_Evaluacion_Test.csv"
)

df_results.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nResultados guardados en:")
print(OUTPUT_PATH)