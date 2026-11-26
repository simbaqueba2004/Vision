import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from autogluon.tabular import TabularPredictor

RUTA_EXTRACTOR = r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Entrega #4\extractor_efficientnet.keras"

RUTA_PROFESOR = r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Entrega #4\AutogluonModels\ag-20261126_083638"

extractor = keras.models.load_model(
    RUTA_EXTRACTOR,
    compile=False
)

profesor = TabularPredictor.load(RUTA_PROFESOR)

CLASSES = list(profesor.class_labels)

NUM_CLASES = len(CLASSES)
IMG_SIZE = (256, 256)

print("Profesor cargado correctamente")
print("Clases:", CLASSES)


######################################


DATASET_PATH = r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Prueba #2\data\Train"

rutas = []
etiquetas = []

for i, clase in enumerate(CLASSES):

    carpeta = os.path.join(DATASET_PATH, clase)

    for archivo in sorted(os.listdir(carpeta)):

        if archivo.lower().endswith((".jpg", ".jpeg", ".png")):

            rutas.append(os.path.join(carpeta, archivo))
            etiquetas.append(i)

X_paths = np.array(rutas)
y = np.array(etiquetas, dtype=np.int32)

print("Imágenes:", len(X_paths))
print("Clases:", NUM_CLASES)

########################

from sklearn.model_selection import train_test_split

X_train_paths, X_val_paths, y_train, y_val = train_test_split(
    X_paths,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Entrenamiento:", len(X_train_paths))
print("Validación:", len(X_val_paths))

##########################

def preparar_imagen(path):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    return tf.cast(image, tf.float32)


def obtener_probabilidades_profesor(rutas):

    ds = tf.data.Dataset.from_tensor_slices(rutas)

    ds = ds.map(
        preparar_imagen,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(32).prefetch(tf.data.AUTOTUNE)

    # EfficientNetB0 extrae las 1280 características
    caracteristicas = extractor.predict(ds, verbose=1)

    # Convertir características a DataFrame
    columnas = [
        f"f_{i}" for i in range(caracteristicas.shape[1])
    ]

    df = pd.DataFrame(
        caracteristicas,
        columns=columnas
    )

    # AutoGluon genera las probabilidades
    probabilidades = profesor.predict_proba(df)

    # Asegurar el mismo orden de las cuatro clases
    probabilidades = probabilidades.reindex(
        columns=CLASSES
    )

    return probabilidades.to_numpy(dtype=np.float32)


# Solamente imágenes de entrenamiento
y_profesor = obtener_probabilidades_profesor(X_train_paths)

print("Probabilidades generadas:", y_profesor.shape)

###################################################################
def crear_alumno_mobilenet(
    input_shape=(256, 256, 3),
    num_clases=4
):

    base = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    # Congelar inicialmente el backbone
    base.trainable = False

    inputs = keras.Input(shape=input_shape)

    # Preprocesamiento específico de MobileNetV2
    x = keras.applications.mobilenet_v2.preprocess_input(
        inputs
    )

    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.3)(x)

    logits = layers.Dense(
        num_clases,
        activation=None,
        name="logits_alumno"
    )(x)

    return keras.Model(
        inputs,
        logits,
        name="Alumno_MobileNetV2"
    )


alumno = crear_alumno_mobilenet(
    input_shape=(256, 256, 3),
    num_clases=4
)

print("Parámetros del alumno:", alumno.count_params())
#############################################################

def preparar_datos_kd(path, label, prob_profesor):

    image = preparar_imagen(path)

    return image, label, prob_profesor


dataset_train = tf.data.Dataset.from_tensor_slices(
    (X_train_paths, y_train, y_profesor)
)

dataset_train = dataset_train.map(
    preparar_datos_kd,
    num_parallel_calls=tf.data.AUTOTUNE
)

BATCH_SIZE = 32

dataset_train = (
    dataset_train
    .shuffle(len(X_train_paths))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


dataset_val = tf.data.Dataset.from_tensor_slices(
    (X_val_paths, y_val)
)

dataset_val = dataset_val.map(
    lambda path, label: (
        preparar_imagen(path),
        label
    ),
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset_val = dataset_val.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

########################################################

loss_hard_fn = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True
)

optimizador = keras.optimizers.Adam(
    learning_rate=1e-3
)

ALPHA = 0.3
TEMPERATURA = 1.0


@tf.function
def paso_destilacion(x_batch, y_batch, prob_profesor):

    with tf.GradientTape() as tape:

        logits_alumno = alumno(
            x_batch,
            training=True
        )

        # Pérdida con etiquetas reales
        loss_real = loss_hard_fn(
            y_batch,
            logits_alumno
        )

        # Probabilidades del alumno
        prob_alumno = tf.nn.softmax(
            logits_alumno / TEMPERATURA,
            axis=-1
        )

        # Divergencia KL
        loss_kd = tf.reduce_mean(
            tf.reduce_sum(
                prob_profesor * (
                    tf.math.log(
                        tf.clip_by_value(prob_profesor, 1e-7, 1.0)
                    )
                    -
                    tf.math.log(
                        tf.clip_by_value(prob_alumno, 1e-7, 1.0)
                    )
                ),
                axis=-1
            )
        )

        # Pérdida total
        loss_total = (
            ALPHA * loss_real
            +
            (1.0 - ALPHA) * loss_kd
        )

    gradientes = tape.gradient(
        loss_total,
        alumno.trainable_variables
    )

    optimizador.apply_gradients(
        zip(gradientes, alumno.trainable_variables)
    )

    predicciones = tf.argmax(
        logits_alumno,
        axis=-1,
        output_type=tf.int32
    )

    accuracy = tf.reduce_mean(
        tf.cast(predicciones == y_batch, tf.float32)
    )

    return loss_total, loss_real, loss_kd, accuracy

##################################################

EPOCHS = 20

for epoch in range(1, EPOCHS + 1):

    resultados = []

    for x_batch, y_batch, prob_profesor in dataset_train:

        resultado = paso_destilacion(
            x_batch,
            y_batch,
            prob_profesor
        )

        resultados.append([
            float(v.numpy()) for v in resultado
        ])

    resultados = np.array(resultados)

    # Evaluación de validación
    predicciones_val = []

    for x_val, y_val_batch in dataset_val:

        logits = alumno(x_val, training=False)

        pred = tf.argmax(
            logits,
            axis=-1,
            output_type=tf.int32
        )

        predicciones_val.extend(pred.numpy())

    accuracy_val = np.mean(
        np.array(predicciones_val) == y_val
    )

    print(
        f"Época {epoch:02d}/{EPOCHS} | "
        f"Loss: {resultados[:,0].mean():.4f} | "
        f"Real: {resultados[:,1].mean():.4f} | "
        f"KD: {resultados[:,2].mean():.4f} | "
        f"Acc Train: {resultados[:,3].mean()*100:.2f}% | "
        f"Acc Val: {accuracy_val*100:.2f}%"
    )

print("Destilación completada.")


####################################


RUTA_ALUMNO = os.path.join(
    r"C:\Users\espar\Documents\Proyecto\Vision\Vision\Entrega #4",
    "alumno_cnn_MN.keras"
)

alumno.save(RUTA_ALUMNO)

print("Alumno guardado correctamente")
print("Ruta:", RUTA_ALUMNO)
print("Existe:", os.path.exists(RUTA_ALUMNO))