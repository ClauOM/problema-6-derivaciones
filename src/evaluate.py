
import re
import unicodedata

import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.classifier import ClasificadorDerivaciones


def normalizar(texto):
    """Pasa el texto a minúsculas y elimina tildes."""
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(
        caracter for caracter in texto
        if unicodedata.category(caracter) != "Mn"
    )
    return texto


# ----------------------------------------
# BASELINE: clasificación por palabras clave
# ----------------------------------------

def baseline_especialidad(texto):
    texto = normalizar(texto)

    reglas = {
        "Cardiología": [
            "cardiologia", "dolor de pecho", "palpitaciones",
            "presion arterial", "hipertension"
        ],
        "Traumatología": [
            "traumatologia", "fractura", "articulacion",
            "dolor lumbar", "rodilla", "hombro"
        ],
        "Dermatología": [
            "dermatologia", "piel", "lunar", "erupcion",
            "lesion cutanea", "ampollas"
        ],
        "Gastroenterología": [
            "gastroenterologia", "sangrado digestivo",
            "dolor abdominal", "dificultad para tragar",
            "digestivo", "estomago"
        ],
        "Salud mental": [
            "salud mental", "ansiedad", "depresion",
            "estres", "suicidio", "ideas de hacerse dano"
        ]
    }

    for especialidad, palabras in reglas.items():
        if any(palabra in texto for palabra in palabras):
            return especialidad

    return "Otra"


def baseline_urgencia(texto):
    texto = normalizar(texto)

    palabras_urgentes = [
        "dolor de pecho",
        "desmayo",
        "palpitaciones",
        "sangrado digestivo",
        "perdida de fuerza",
        "compromiso de esfinteres",
        "fractura expuesta",
        "ideas de suicidio",
        "plan suicida",
        "ampollas en mucosas"
    ]

    palabras_preferentes = [
        "dolor persistente",
        "no mejora con tratamiento",
        "lunar que cambia",
        "baja de peso",
        "dificultad progresiva para tragar",
        "hipertension sin control"
    ]

    # Evita considerar algunas señales como presentes
    # cuando aparecen expresamente negadas.
    for palabra in palabras_urgentes:
        posicion = texto.find(palabra)

        if posicion >= 0:
            contexto = texto[max(0, posicion - 35):posicion]

            negaciones = [
                "sin ",
                "no presenta ",
                "niega ",
                "ausencia de "
            ]

            if not any(n in contexto for n in negaciones):
                return "Urgente"

    if any(palabra in texto for palabra in palabras_preferentes):
        return "Preferente"

    return "Regular"


# ----------------------------------------
# EVALUACIÓN
# ----------------------------------------

def evaluar():
    derivaciones = pd.read_csv("data/derivaciones.csv")
    etiquetas = pd.read_csv("data/etiquetas.csv")

    from src.scrubber import anonimizar_texto

    derivaciones["texto_anonimizado"] = (
        derivaciones["texto"].apply(anonimizar_texto)
    )

    datos = derivaciones.merge(
        etiquetas,
        on="derivacion_id",
        how="inner",
        validate="one_to_one"
    )

    datos = datos.dropna(
        subset=["texto_anonimizado", "especialidad", "urgencia"]
    ).reset_index(drop=True)

    textos = datos["texto_anonimizado"].astype(str)
    y_especialidad = datos["especialidad"]
    y_urgencia = datos["urgencia"]

    # Cinco particiones estratificadas.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    clasificador = ClasificadorDerivaciones()

    # Predicciones fuera de muestra para especialidad.
    pred_especialidad = cross_val_predict(
        clasificador._crear_modelo(),
        textos,
        y_especialidad,
        cv=cv
    )

    # Predicciones fuera de muestra para urgencia.
    pred_urgencia = cross_val_predict(
        clasificador._crear_modelo(),
        textos,
        y_urgencia,
        cv=cv
    )

    # Predicciones del baseline.
    base_especialidad = textos.apply(
        baseline_especialidad
    )

    base_urgencia = textos.apply(
        baseline_urgencia
    )

    # Mostrar métricas.
    print("\n========== RESULTADOS DEL MODELO ML ==========")

    print("\nESPECIALIDAD")
    print("Accuracy:", round(
        accuracy_score(y_especialidad, pred_especialidad), 3
    ))
    print("F1 macro:", round(
        f1_score(
            y_especialidad,
            pred_especialidad,
            average="macro",
            zero_division=0
        ), 3
    ))

    print("\nURGENCIA")
    print("Accuracy:", round(
        accuracy_score(y_urgencia, pred_urgencia), 3
    ))
    print("F1 macro:", round(
        f1_score(
            y_urgencia,
            pred_urgencia,
            average="macro",
            zero_division=0
        ), 3
    ))

    print("\n========== BASELINE: PALABRAS CLAVE ==========")

    print("\nESPECIALIDAD")
    print("Accuracy:", round(
        accuracy_score(y_especialidad, base_especialidad), 3
    ))
    print("F1 macro:", round(
        f1_score(
            y_especialidad,
            base_especialidad,
            average="macro",
            zero_division=0
        ), 3
    ))

    print("\nURGENCIA")
    print("Accuracy:", round(
        accuracy_score(y_urgencia, base_urgencia), 3
    ))
    print("F1 macro:", round(
        f1_score(
            y_urgencia,
            base_urgencia,
            average="macro",
            zero_division=0
        ), 3
    ))

    # Comprobar el error de seguridad más grave.
    errores_graves = datos[
        (y_urgencia == "Urgente") &
        (pred_urgencia == "Regular")
    ]

    print("\n========== CONTROL DE SEGURIDAD ==========")
    print(
        "Urgentes clasificadas como Regulares:",
        len(errores_graves)
    )

    # Guardar predicciones para revisar errores.
    resultados = datos[
        ["derivacion_id", "texto_anonimizado"]
    ].copy()

    resultados["especialidad_real"] = y_especialidad
    resultados["especialidad_modelo"] = pred_especialidad
    resultados["urgencia_real"] = y_urgencia
    resultados["urgencia_modelo"] = pred_urgencia
    resultados["especialidad_baseline"] = base_especialidad
    resultados["urgencia_baseline"] = base_urgencia

    resultados.to_csv(
        "outputs/evaluacion.csv",
        index=False,
        encoding="utf-8-sig"
    )

    errores = resultados[
        (resultados["especialidad_real"] != resultados["especialidad_modelo"]) |
        (resultados["urgencia_real"] != resultados["urgencia_modelo"])
    ]

    print("\n========== ALGUNOS CASOS PARA REVISAR ==========")
    print(
        errores[
            [
                "derivacion_id",
                "especialidad_real",
                "especialidad_modelo",
                "urgencia_real",
                "urgencia_modelo"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nEvaluación terminada.")
    print("Resultados guardados en outputs/evaluacion.csv")


if __name__ == "__main__":
    evaluar()
