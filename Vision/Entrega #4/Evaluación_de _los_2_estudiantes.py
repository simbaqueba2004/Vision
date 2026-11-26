
# ============================================================
# EVALUACIÓN COMPARATIVA DE DOS MODELOS ESTUDIANTES
# CNN PERSONALIZADA vs MOBILENETV2
#
# Métricas:
# 1. Accuracy
# 2. Precision
# 3. Recall
# 4. F1-score
# 5. Matriz de confusión
# 6. Tiempo promedio de inferencia
#
# IMPORTANTE:
# Test se utiliza exclusivamente para evaluación.
# ============================================================

import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 1. RUTAS
# ============================================================

CARPETA_PROYECTO = (
    r"C:\Users\espar\Documents\Proyecto\Vision"
    r"\Vision\Entrega #4"
)

RUTA_CNN = os.path.join(
    CARPETA_PROYECTO,
    "alumno_cnn.keras"
)

RUTA_MOBILENET = os.path.join(
    CARPETA_PROYECTO,
    "alumno_cnn_MN.keras"
)

RUTA_TEST = (
    r"C:\Users\espar\Documents\Proyecto\Vision"
    r"\Vision\Prueba #2\data\Test"
)

CARPETA_RESULTADOS = os.path.join(
    CARPETA_PROYECTO,
    "Resultados_Evaluacion"
)

os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

# Orden EXACTO utilizado durante el entrenamiento
CLASSES = [
    "Common_Rust",
    "Corn_Blight",
    "Gray_Leaf_Spot",
    "Healthy"
]

NUM_CLASES = len(CLASSES)
IMG_SIZE = (256, 256)

# ============================================================
# 2. VERIFICAR ARCHIVOS
# ============================================================

for ruta in [RUTA_CNN, RUTA_MOBILENET, RUTA_TEST]:

    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontró la ruta: {ruta}"
        )

print("Rutas verificadas correctamente.")

# ============================================================
# 3. CARGAR LOS DOS ESTUDIANTES
# ============================================================

cnn = keras.models.load_model(
    RUTA_CNN,
    compile=False
)

mobilenet = keras.models.load_model(
    RUTA_MOBILENET,
    compile=False
)

print("\nMODELOS CARGADOS")

print("CNN:", cnn.name)
print("MobileNet:", mobilenet.name)

# Verificar salidas
assert cnn.output_shape[-1] == NUM_CLASES
assert mobilenet.output_shape[-1] == NUM_CLASES

# ============================================================
# 4. CARGAR IMÁGENES DE TEST
# ============================================================

rutas_test = []
y_test = []

for indice, clase in enumerate(CLASSES):

    carpeta = os.path.join(RUTA_TEST, clase)

    if not os.path.isdir(carpeta):
        raise FileNotFoundError(
            f"No existe la carpeta de la clase: {carpeta}"
        )

    archivos = sorted(os.listdir(carpeta))

    for archivo in archivos:

        if archivo.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            rutas_test.append(
                os.path.join(carpeta, archivo)
            )

            y_test.append(indice)

X_test_paths = np.array(rutas_test)
y_test = np.array(y_test, dtype=np.int32)

if len(y_test) == 0:
    raise ValueError("No se encontraron imágenes en Test.")

print("\nDISTRIBUCIÓN DEL TEST")

for i, clase in enumerate(CLASSES):

    cantidad = np.sum(y_test == i)

    print(f"{clase}: {cantidad}")

print("Total de imágenes:", len(y_test))

# ============================================================
# 5. PREPROCESAMIENTO
# ============================================================

def preparar_imagen(path):

    imagen = tf.io.read_file(path)

    imagen = tf.io.decode_image(
        imagen,
        channels=3,
        expand_animations=False
    )

    imagen.set_shape([None, None, 3])

    imagen = tf.image.resize(
        imagen,
        IMG_SIZE
    )

    imagen = tf.cast(imagen, tf.float32)

    # Agregar dimensión de batch
    imagen = tf.expand_dims(imagen, axis=0)

    return imagen


# ============================================================
# 6. FUNCIÓN DE EVALUACIÓN
# ============================================================

def evaluar_modelo(modelo, nombre):

    print("\n" + "=" * 60)
    print("EVALUANDO:", nombre)
    print("=" * 60)

    # Función compilada para inferencia
    inferencia = tf.function(
        lambda x: modelo(x, training=False)
    )

    # Calentamiento para evitar medir la primera
    # ejecución, que puede incluir inicialización/trazado.

    imagen_calentamiento = preparar_imagen(
        X_test_paths[0]
    )

    for _ in range(10):

        salida = inferencia(imagen_calentamiento)

        # Sincronizar ejecución
        _ = salida.numpy()

    predicciones = []

    tiempos = []

    # Evaluar imagen por imagen
    for i, ruta in enumerate(X_test_paths):

        imagen = preparar_imagen(ruta)

        # Medir únicamente la inferencia del modelo
        inicio = time.perf_counter()

        logits = inferencia(imagen)

        # Sincronizar para medir el tiempo real
        logits = logits.numpy()

        fin = time.perf_counter()

        tiempo_ms = (fin - inicio) * 1000

        tiempos.append(tiempo_ms)

        prediccion = np.argmax(
            logits,
            axis=1
        )[0]

        predicciones.append(prediccion)

        if (i + 1) % 100 == 0:

            print(
                f"Procesadas: {i+1}/{len(X_test_paths)}"
            )

    predicciones = np.array(
        predicciones,
        dtype=np.int32
    )

    # ========================================================
    # MÉTRICAS
    # ========================================================

    accuracy = accuracy_score(
        y_test,
        predicciones
    )

    precision_macro = precision_score(
        y_test,
        predicciones,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_test,
        predicciones,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        predicciones,
        average="macro",
        zero_division=0
    )

    precision_weighted = precision_score(
        y_test,
        predicciones,
        average="weighted",
        zero_division=0
    )

    recall_weighted = recall_score(
        y_test,
        predicciones,
        average="weighted",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        predicciones,
        average="weighted",
        zero_division=0
    )

    # ========================================================
    # TIEMPO DE INFERENCIA
    # ========================================================

    tiempo_promedio = np.mean(tiempos)
    tiempo_mediano = np.median(tiempos)
    tiempo_total = np.sum(tiempos)

    # ========================================================
    # MATRIZ DE CONFUSIÓN
    # ========================================================

    matriz = confusion_matrix(
        y_test,
        predicciones,
        labels=np.arange(NUM_CLASES)
    )

    # ========================================================
    # REPORTE
    # ========================================================

    print("\nRESULTADOS")

    print(f"Accuracy: {accuracy*100:.2f}%")

    print(
        f"Precision Macro: {precision_macro*100:.2f}%"
    )

    print(
        f"Recall Macro: {recall_macro*100:.2f}%"
    )

    print(
        f"F1-score Macro: {f1_macro*100:.2f}%"
    )

    print(
        f"Precision Weighted: {precision_weighted*100:.2f}%"
    )

    print(
        f"Recall Weighted: {recall_weighted*100:.2f}%"
    )

    print(
        f"F1-score Weighted: {f1_weighted*100:.2f}%"
    )

    print("\nTIEMPO DE INFERENCIA")

    print(
        f"Promedio: {tiempo_promedio:.4f} ms/imagen"
    )

    print(
        f"Mediana: {tiempo_mediano:.4f} ms/imagen"
    )

    print(
        f"Tiempo acumulado: {tiempo_total/1000:.4f} segundos"
    )

    # ========================================================
    # REPORTE POR CLASE
    # ========================================================

    print("\nREPORTE DE CLASIFICACIÓN")

    reporte = classification_report(
        y_test,
        predicciones,
        labels=np.arange(NUM_CLASES),
        target_names=CLASSES,
        zero_division=0
    )

    print(reporte)

# ========================================================
# MATRIZ DE CONFUSIÓN CON MATPLOTLIB
 # ========================================================
    
    matriz = confusion_matrix(
        y_test,
        predicciones,
        labels=np.arange(NUM_CLASES)
    )
    
    plt.figure(figsize=(9, 7))
    
    plt.imshow(
        matriz,
        interpolation="nearest",
        cmap="Blues"
    )
    
    plt.title(f"Matriz de confusión - {nombre}")
    plt.colorbar()
    
    ticks = np.arange(NUM_CLASES)
    
    plt.xticks(
        ticks,
        CLASSES,
        rotation=45,
        ha="right"
    )
    
    plt.yticks(
        ticks,
        CLASSES
    )
    
    # Mostrar valores dentro de cada celda
    for i in range(NUM_CLASES):
        for j in range(NUM_CLASES):
        
            plt.text(
                j,
                i,
                str(matriz[i, j]),
                ha="center",
                va="center",
                color="black"
            )
        
    plt.xlabel("Predicción")
    plt.ylabel("Etiqueta real")
    
    plt.tight_layout()
    
    ruta_matriz = os.path.join(
        CARPETA_RESULTADOS,
        f"matriz_{nombre}.png"
    )

    plt.savefig(
        ruta_matriz,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # GUARDAR REPORTE POR CLASE
    # ========================================================

    reporte_dict = classification_report(
        y_test,
        predicciones,
        labels=np.arange(NUM_CLASES),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    df_reporte = pd.DataFrame(
        reporte_dict
    ).transpose()

    df_reporte.to_csv(
        os.path.join(
            CARPETA_RESULTADOS,
            f"reporte_{nombre}.csv"
        )
    )

    # ========================================================
    # RESULTADOS GENERALES
    # ========================================================

    resultados = {

        "Modelo": nombre,

        "Accuracy (%)": accuracy * 100,

        "Precision Macro (%)": precision_macro * 100,

        "Recall Macro (%)": recall_macro * 100,

        "F1 Macro (%)": f1_macro * 100,

        "Precision Weighted (%)": precision_weighted * 100,

        "Recall Weighted (%)": recall_weighted * 100,

        "F1 Weighted (%)": f1_weighted * 100,

        "Tiempo promedio (ms)": tiempo_promedio,

        "Tiempo mediano (ms)": tiempo_mediano,

        "Tiempo total (s)": tiempo_total / 1000
    }

    return resultados, matriz, predicciones


# ============================================================
# 7. EVALUAR CNN PERSONALIZADA
# ============================================================

resultados_cnn, matriz_cnn, pred_cnn = evaluar_modelo(
    cnn,
    "CNN"
)

# ============================================================
# 8. EVALUAR MOBILENETV2
# ============================================================

resultados_mobilenet, matriz_mobilenet, pred_mobilenet = evaluar_modelo(
    mobilenet,
    "MobileNetV2"
)

# ============================================================
# 9. COMPARACIÓN FINAL
# ============================================================

df_comparacion = pd.DataFrame([
    resultados_cnn,
    resultados_mobilenet
])

print("\n")
print("=" * 70)
print("COMPARACIÓN FINAL DE LOS DOS ESTUDIANTES")
print("=" * 70)

print(
    df_comparacion.to_string(index=False)
)

# Guardar resultados
ruta_comparacion = os.path.join(
    CARPETA_RESULTADOS,
    "comparacion_estudiantes.csv"
)

df_comparacion.to_csv(
    ruta_comparacion,
    index=False
)

# ============================================================
# 10. GUARDAR PREDICCIONES
# ============================================================

df_predicciones = pd.DataFrame({

    "Imagen": [
        os.path.basename(ruta)
        for ruta in X_test_paths
    ],

    "Clase_real": [
        CLASSES[i] for i in y_test
    ],

    "Prediccion_CNN": [
        CLASSES[i] for i in pred_cnn
    ],

    "Prediccion_MobileNetV2": [
        CLASSES[i] for i in pred_mobilenet
    ]

})

df_predicciones.to_csv(
    os.path.join(
        CARPETA_RESULTADOS,
        "predicciones_test.csv"
    ),
    index=False
)

print("\nEVALUACIÓN COMPLETADA")

print("Resultados guardados en:")
print(CARPETA_RESULTADOS)
