import os
import numpy as np

dataset_path = r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Prueba #2\data\Train"

classes = ["Common_Rust", "Corn_Blight", "Healthy", "Gray_Leaf_Spot"]

list_file_paths = []
list_labels = []

for i, clase in enumerate(classes):

    carpeta = os.path.join(dataset_path, clase)

    for archivo in os.listdir(carpeta):

        if archivo.lower().endswith(('.jpg', '.jpeg', '.png')):

            ruta = os.path.join(carpeta, archivo)

            list_file_paths.append(ruta)

            list_labels.append(i)

# Convertir etiquetas a One-Hot Encoding
list_labels = np.eye(len(classes))[list_labels]

import tensorflow as tf

IMG_SIZE = (256, 256)
BATCH_SIZE = 32

def process_path(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    image = tf.cast(image, tf.float32)

    return image, label
##############################################################################



from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
def crear_extractor_caracteristicas(input_shape=(256, 256, 3)):
 # Cargamos EfficientNetB0 sin la capa de clasificación superior (include_top=False)
 base_model = EfficientNetB0(
 include_top=False,
 weights='imagenet',
 input_shape=input_shape,
 pooling='avg'
 )
 base_model.trainable = False # Congelamos los pesos preentrenados
 return base_model
# Instanciamos el extractor
extractor = crear_extractor_caracteristicas()

# =============================================
# ESTA DESCARGANDO LA RED PREENTRENADA EFFICIENTNETB0
# =============================================

import pandas as pd

# Supongamos que tenemos las rutas de las imágenes y sus etiquetas correspondientes
# list_file_paths = [...]
# list_labels = [...] (Array NumPy con formato one-hot o multiclase

predict_ds = tf.data.Dataset.from_tensor_slices((list_file_paths, list_labels))
predict_ds = predict_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
predict_ds = predict_ds.batch(32).prefetch(buffer_size=tf.data.AUTOTUNE)


# 1. Extraer los vectores de características (embeddings)
features = extractor.predict(predict_ds)

# 2. Convertir a DataFrame tabular
df_features = pd.DataFrame(features, columns=[f'f_{i}' for i in range(features.shape[1])])
df_labels = pd.DataFrame(list_labels, columns=['clase_0', 'clase_1', 'clase_2', 'clase_3'])

# 3. Unificar en una sola tabla lista para machine learning tabular
df_final = pd.concat([df_features, df_labels], axis=1)

# Convertir las etiquetas One-Hot en nombres de clases
df_labels['clase'] = np.array(classes)[
    np.argmax(list_labels, axis=1)
]
df_final = pd.concat(
    [df_features, df_labels],
    axis=1
)

# Crear DataFrame para el entrenamiento sin las columnas One-Hot
df_model = df_final.drop(
    columns=['clase_0', 'clase_1', 'clase_2', 'clase_3']
)

from autogluon.tabular import TabularPredictor

# Definimos la columna objetivo (target) a predecir
target_col = 'clase'

print(f"--- AutoGluon entrenando cabeza de decisión para: {target_col} ---")

predictor = TabularPredictor(
    label='clase',
    problem_type='multiclass',
    eval_metric='accuracy'
).fit(
    train_data=df_model,
    time_limit=300
)

# Predicción en conjunto de prueba
# y_pred = predictor.predict(df_test_final)

print(predictor.class_labels)
print(predictor.leaderboard())

predictor.save("profesor_entrenado.keras")

print("Profesor guardado correctamente.")

from autogluon.tabular import TabularPredictor

RUTA_PROFESOR = r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Entrega #4\AutogluonModels\ag-20261126_083638"

profesor = TabularPredictor.load(RUTA_PROFESOR)

print("Profesor recuperado correctamente")
print("Mejor modelo:", profesor.model_best)
print("Clases:", profesor.class_labels)

extractor.save("extractor_efficientnet.keras")

print("Extractor guardado correctamente")

print("Entrada extractor:", extractor.input_shape)
print("Salida extractor:", extractor.output_shape)
print("Clases profesor:", profesor.class_labels)