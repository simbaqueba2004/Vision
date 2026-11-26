
# ============================================================
# COMPARACION: MAESTRO vs ESTUDIANTE
# Proyecto: Clasificacion de enfermedades del maiz
# Evaluacion sobre el mismo conjunto TEST
# ============================================================

import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf

from autogluon.tabular import TabularPredictor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

# ============================================================
# 1. RUTAS
# ============================================================

RUTA_EXTRACTOR = (
    r"C:\Users\espar\Documents\Proyecto\Vision\Vision"
    r"\Entrega #4\extractor_efficientnet.keras"
)

RUTA_MAESTRO = (
    r"C:\Users\espar\Documents\Proyecto\Vision\Vision"
    r"\Entrega #4\AutogluonModels\ag-20261126_083638"
)

RUTA_ESTUDIANTE = (
    r"C:\Users\espar\Documents\Proyecto\Vision\Vision"
    r"\Entrega #4\alumno_cnn_MN.keras"
)

RUTA_TEST = (
    r"C:\Users\espar\Documents\Proyecto\Vision\Vision"
    r"\Prueba #2\data\Test"
)

RUTA_RESULTADOS = os.path.dirname(RUTA_ESTUDIANTE)

CLASSES = [
    "Common_Rust",
    "Corn_Blight",
    "Gray_Leaf_Spot",
    "Healthy"
]

# ============================================================
# 2. FUNCIONES AUXILIARES
# ============================================================

def cargar_imagen(ruta):
    """
    Preprocesamiento compartido.
    Resize 256x256, RGB y float32.
    No se divide entre 255.
    """
    imagen = tf.io.read_file(ruta)

    imagen = tf.io.decode_image(
        imagen,
        channels=3,
        expand_animations=False
    )

    imagen = tf.image.resize(imagen, [256, 256])
    imagen = tf.cast(imagen, tf.float32)

    return tf.expand_dims(imagen, axis=0)


def tamano_carpeta_mb(ruta):
    total = 0

    for raiz, carpetas, archivos in os.walk(ruta):
        for archivo in archivos:
            ruta_archivo = os.path.join(raiz, archivo)

            if os.path.isfile(ruta_archivo):
                total += os.path.getsize(ruta_archivo)

    return total / (1024 ** 2)


def tamano_archivo_mb(ruta):
    return os.path.getsize(ruta) / (1024 ** 2)


# ============================================================
# 3. VERIFICAR RUTAS
# ============================================================

for ruta in [
    RUTA_EXTRACTOR,
    RUTA_MAESTRO,
    RUTA_ESTUDIANTE,
    RUTA_TEST
]:
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontro la ruta: {ruta}"
        )

# ============================================================
# 4. CARGAR LOS DOS MODELOS
# ============================================================

print("\nCargando Maestro...")

extractor = tf.keras.models.load_model(
    RUTA_EXTRACTOR,
    compile=False
)

maestro = TabularPredictor.load(
    RUTA_MAESTRO
)

print("Cargando Estudiante...")

estudiante = tf.keras.models.load_model(
    RUTA_ESTUDIANTE,
    compile=False
)

print("\nModelos cargados correctamente.")

# ============================================================
# 5. PARAMETROS Y TAMANOS
# ============================================================

# Estudiante
parametros_estudiante = estudiante.count_params()

tamano_estudiante = tamano_archivo_mb(
    RUTA_ESTUDIANTE
)

# Maestro
parametros_efficientnet = extractor.count_params()

tamano_extractor = tamano_archivo_mb(
    RUTA_EXTRACTOR
)

tamano_autogluon = tamano_carpeta_mb(
    RUTA_MAESTRO
)

tamano_maestro = (
    tamano_extractor + tamano_autogluon
)

# ============================================================
# 6. IDENTIFICAR IMAGENES DE TEST
# ============================================================

rutas_imagenes = []
y_real = []

extensiones = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for clase in CLASSES:

    carpeta = os.path.join(RUTA_TEST, clase)

    if not os.path.isdir(carpeta):
        raise FileNotFoundError(
            f"No existe la carpeta de clase: {carpeta}"
        )

    for archivo in sorted(os.listdir(carpeta)):

        if archivo.lower().endswith(extensiones):

            rutas_imagenes.append(
                os.path.join(carpeta, archivo)
            )

            y_real.append(clase)

y_real = np.array(y_real)

print("\nImagenes encontradas:", len(rutas_imagenes))

if len(rutas_imagenes) == 0:
    raise ValueError("No se encontraron imagenes de Test.")

# ============================================================
# 7. CALENTAMIENTO
# ============================================================

print("\nRealizando calentamiento...")

imagen_inicial = cargar_imagen(rutas_imagenes[0])

# Calentar extractor y AutoGluon
caracteristicas = extractor(
    imagen_inicial,
    training=False
).numpy()

columnas = [
    f"f_{i}" for i in range(caracteristicas.shape[1])
]

df_inicial = pd.DataFrame(
    caracteristicas,
    columns=columnas
)

_ = maestro.predict_proba(df_inicial)

# Calentar estudiante
_ = estudiante(
    imagen_inicial,
    training=False
).numpy()

# ============================================================
# 8. EVALUACION DE AMBOS MODELOS
# ============================================================

predicciones_maestro = []
predicciones_estudiante = []

tiempos_maestro = []
tiempos_estudiante = []

print("\nEvaluando ambos modelos sobre TEST...\n")

for i, ruta in enumerate(rutas_imagenes):

    imagen = cargar_imagen(ruta)

    # --------------------------------------------------------
    # MAESTRO: EfficientNetB0 + AutoGluon
    # --------------------------------------------------------

    inicio = time.perf_counter()

    caracteristicas = extractor(
        imagen,
        training=False
    ).numpy()

    df_caracteristicas = pd.DataFrame(
        caracteristicas,
        columns=columnas
    )

    probabilidades = maestro.predict_proba(
        df_caracteristicas
    )

    # Alinear las probabilidades con el orden de CLASSES
    probabilidades = probabilidades.reindex(
        columns=CLASSES,
        fill_value=0
    )

    probabilidades = probabilidades.to_numpy()

    pred_maestro = CLASSES[
        np.argmax(probabilidades[0])
    ]

    fin = time.perf_counter()

    tiempos_maestro.append(
        (fin - inicio) * 1000
    )

    predicciones_maestro.append(pred_maestro)

    # --------------------------------------------------------
    # ESTUDIANTE: CNN personalizada destilada
    # --------------------------------------------------------

    inicio = time.perf_counter()

    salida = estudiante(
        imagen,
        training=False
    ).numpy()

    pred_estudiante = CLASSES[
        np.argmax(salida[0])
    ]

    fin = time.perf_counter()

    tiempos_estudiante.append(
        (fin - inicio) * 1000
    )

    predicciones_estudiante.append(pred_estudiante)

    if (i + 1) % 100 == 0:
        print(
            f"Procesadas {i + 1}/{len(rutas_imagenes)} imagenes"
        )

# ============================================================
# 9. CALCULAR METRICAS
# ============================================================

def calcular_metricas(y_real, y_pred):

    return {
        "Accuracy (%)": accuracy_score(
            y_real, y_pred
        ) * 100,

        "Precision Macro (%)": precision_score(
            y_real, y_pred,
            average="macro",
            zero_division=0
        ) * 100,

        "Recall Macro (%)": recall_score(
            y_real, y_pred,
            average="macro",
            zero_division=0
        ) * 100,

        "F1 Macro (%)": f1_score(
            y_real, y_pred,
            average="macro",
            zero_division=0
        ) * 100,

        "F1 Weighted (%)": f1_score(
            y_real, y_pred,
            average="weighted",
            zero_division=0
        )
    }


metricas_maestro = calcular_metricas(
    y_real,
    predicciones_maestro
)

metricas_estudiante = calcular_metricas(
    y_real,
    predicciones_estudiante
)

# ============================================================
# 10. CALCULAR TIEMPOS Y FPS
# ============================================================

tiempo_maestro = np.mean(tiempos_maestro)
tiempo_estudiante = np.mean(tiempos_estudiante)

fps_maestro = 1000 / tiempo_maestro
fps_estudiante = 1000 / tiempo_estudiante

# ============================================================
# 11. CONSTRUIR TABLA COMPARATIVA
# ============================================================

tabla = pd.DataFrame([
    {
        "Modelo": "MAESTRO",
        **metricas_maestro,

        "Parametros": (
            f"EfficientNetB0: {parametros_efficientnet:,}; "
            "AutoGluon: ensemble no comparable"
        ),

        "Tamano (MB)": tamano_maestro,
        "Tiempo (ms/imagen)": tiempo_maestro,
        "FPS estimados": fps_maestro
    },

    {
        "Modelo": "ESTUDIANTE CNN",
        **metricas_estudiante,

        "Parametros": f"{parametros_estudiante:,}",

        "Tamano (MB)": tamano_estudiante,
        "Tiempo (ms/imagen)": tiempo_estudiante,
        "FPS estimados": fps_estudiante
    }
])

# ============================================================
# 12. MOSTRAR RESULTADOS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)

print("\n")
print("=" * 100)
print("       COMPARACION FINAL: MAESTRO VS ESTUDIANTE")
print("=" * 100)

print("\nImagenes evaluadas:", len(y_real))

print("\n", tabla.to_string(index=False))

# ============================================================
# 13. GUARDAR TABLA CSV
# ============================================================

ruta_csv = os.path.join(
    RUTA_RESULTADOS,
    "comparacion_maestro_vs_estudiante.csv"
)

tabla.to_csv(
    ruta_csv,
    index=False,
    encoding="utf-8-sig"
)

print("\nTabla guardada en:")
print(ruta_csv)

# ============================================================
# 14. DIFERENCIAS ENTRE LOS MODELOS
# ============================================================

print("\n")
print("=" * 70)
print("              DIFERENCIAS MAESTRO - ESTUDIANTE")
print("=" * 70)

print(
    "Diferencia Accuracy:",
    round(
        metricas_maestro["Accuracy (%)"] -
        metricas_estudiante["Accuracy (%)"],
        2
    ),
    "puntos porcentuales"
)

print(
    "Diferencia F1 Macro:",
    round(
        metricas_maestro["F1 Macro (%)"] -
        metricas_estudiante["F1 Macro (%)"],
        2
    ),
    "puntos porcentuales"
)

print(
    "Reduccion de tamano del estudiante:",
    round(
        (1 - tamano_estudiante / tamano_maestro) * 100,
        2
    ),
    "%"
)

print(
    "Aceleracion del estudiante:",
    round(
        tiempo_maestro / tiempo_estudiante,
        2
    ),
    "veces"
)

print("\nEVALUACION FINALIZADA.")

############################################################

# ============================================================
# 15. GRAFICA COMPARATIVA MAESTRO VS ESTUDIANTE
# ============================================================

import matplotlib.pyplot as plt
import numpy as np
import os

# Nombres de los modelos
modelos = [
    "Maestro EfficientNetB0 + AutoGluon",
    "Estudiante CNN"
]

# Valores de la evaluacion
# Tamaño total en disco
tamanos = [
    tamano_maestro,
    tamano_estudiante
]

# Parametros en millones
# NOTA: En el maestro solo se cuentan los parametros
# de EfficientNetB0, no los modelos internos de AutoGluon.
parametros = [
    parametros_efficientnet / 1_000_000,
    parametros_estudiante / 1_000_000
]

# Tiempos promedio de inferencia por imagen (ms)
# Estas listas deben proceder de mediciones individuales
# con batch size 1, no de evaluaciones por lotes.
tiempos = [
    np.mean(tiempos_maestro),
    np.mean(tiempos_estudiante)
]

# Accuracy y F1 Macro
accuracy = [
    metricas_maestro["Accuracy (%)"] / 100,
    metricas_estudiante["Accuracy (%)"] / 100
]

f1_macro = [
    metricas_maestro["F1 Macro (%)"] / 100,
    metricas_estudiante["F1 Macro (%)"] / 100
]

# Colores similares a la imagen de referencia
colores = ["#365F7C", "#F16F80"]

# ============================================================
# CREAR FIGURA 2x2
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

fig.suptitle(
    "Comparacion del Modelo Maestro vs Estudiante",
    fontsize=18,
    fontweight="bold"
)

def grafica_barras(ax, valores, titulo, etiqueta_y,
                   decimales=2):

    barras = ax.bar(
        modelos,
        valores,
        color=colores,
        width=0.55
    )

    ax.set_title(titulo, fontsize=15)
    ax.set_ylabel(etiqueta_y, fontsize=12)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        axis="x",
        labelrotation=0,
        labelsize=9
    )

    for barra, valor in zip(barras, valores):

        ax.annotate(
            f"{valor:.{decimales}f}",
            xy=(
                barra.get_x() + barra.get_width() / 2,
                barra.get_height()
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=11
        )

# ============================================================
# GRAFICA 1: TAMANO
# ============================================================

grafica_barras(
    axes[0, 0],
    tamanos,
    "Tamano en disco",
    "MB"
)

# ============================================================
# GRAFICA 2: PARAMETROS
# ============================================================

grafica_barras(
    axes[0, 1],
    parametros,
    "Parametros del componente neuronal",
    "Millones",
    decimales=3
)

# ============================================================
# GRAFICA 3: TIEMPO DE INFERENCIA
# ============================================================

grafica_barras(
    axes[1, 0],
    tiempos,
    "Tiempo de inferencia",
    "ms / imagen"
)

# ============================================================
# GRAFICA 4: ACCURACY Y F1
# ============================================================

ax = axes[1, 1]

x = np.arange(len(modelos))
ancho = 0.35

barras_acc = ax.bar(
    x - ancho / 2,
    accuracy,
    ancho,
    label="Accuracy",
    color=colores[0]
)

barras_f1 = ax.bar(
    x + ancho / 2,
    f1_macro,
    ancho,
    label="F1 Macro",
    color=colores[1]
)

ax.set_title(
    "Rendimiento en Test",
    fontsize=15
)

ax.set_ylabel("Puntuacion")
ax.set_xticks(x)
ax.set_xticklabels(
    modelos,
    fontsize=9
)

ax.legend()
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

for barras in [barras_acc, barras_f1]:

    for barra in barras:

        valor = barra.get_height()

        ax.annotate(
            f"{valor:.3f}",
            xy=(
                barra.get_x() + barra.get_width() / 2,
                valor
            ),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

# ============================================================
# AJUSTES FINALES
# ============================================================

plt.tight_layout(rect=[0, 0, 1, 0.95])

ruta_grafica = os.path.join(
    RUTA_RESULTADOS,
    "grafica_comparacion_maestro_estudiante_MN.png"
)

plt.savefig(
    ruta_grafica,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nGrafica guardada en:")
print(ruta_grafica)
