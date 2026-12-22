
from pathlib import Path
import re

import pandas as pd

from src.scrubber import anonimizar_texto
from src.classifier import ClasificadorDerivaciones
from src.safety_guard import aplicar_control_seguridad
from src.evaluate import baseline_especialidad, baseline_urgencia


def crear_explicacion(texto, motivo, respaldo=False):
    """
    Genera una explicación breve con evidencia clínica
    extraída de la derivación anonimizada.
    """

    texto = str(texto)

    frases_excluir = [
        "derivación desde atención primaria",
        "derivación emitida por el equipo",
        "se entregaron indicaciones generales",
        "se explicó el motivo de la derivación",
        "se solicita evaluación por el especialista",
        "se adjuntan los exámenes de laboratorio",
        "se conversó con la persona",
        "vive con su familia",
        "no tiene alergias conocidas",
        "toma sus medicamentos habituales",
        "paciente en control en el centro",
        "se registran peso y talla",
        "la persona prefiere ser contactada",
        "cuenta con red de apoyo familiar"
    ]

    oraciones = re.split(r'(?<=[.!?;])\s+', texto)

    candidatas = []

    for oracion in oraciones:
        limpia = oracion.strip(" .;")

        if not limpia:
            continue

        normalizada = limpia.lower()

        if any(
            frase in normalizada
            for frase in frases_excluir
        ):
            continue

        # Evitar incorporar datos personales.
        if re.search(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}', limpia):
            continue

        if re.search(r'\+?56\s*9[\s.-]*\d{4}', limpia):
            continue

        if re.search(r'\d{1,2}(?:\.\d{3}){2}-[\dkK]', limpia):
            continue

        candidatas.append(limpia)

    evidencia = (
        candidatas[0]
        if candidatas
        else "No se identificó evidencia clínica específica; requiere revisión humana."
    )

    evidencia = " ".join(evidencia.split()[:20])

    if respaldo:
        explicacion = f"Respaldo por reglas. Evidencia: {evidencia}"
    else:
        explicacion = f"Evidencia: {evidencia}"

    if motivo:
        explicacion += f". {motivo}"

    return " ".join(explicacion.split()[:30])


def ejecutar():

    carpeta_salida = Path("outputs")
    carpeta_salida.mkdir(exist_ok=True)

    # 1. Cargar y anonimizar derivaciones.
    derivaciones = pd.read_csv("data/derivaciones.csv")

    derivaciones["texto_anonimizado"] = (
        derivaciones["texto"].apply(anonimizar_texto)
    )

    # 2. Entrenar el clasificador.
    etiquetas = pd.read_csv("data/etiquetas.csv")

    clasificador = ClasificadorDerivaciones()
    respaldo_general = False

    try:
        total = clasificador.entrenar(
            derivaciones,
            etiquetas
        )

        print("Modelo ML entrenado correctamente.")
        print("Derivaciones utilizadas:", total)

    except Exception as error:
        print("Error al entrenar el modelo:", error)
        print("Se utilizará el baseline como respaldo.")
        respaldo_general = True

    resultados = []

    # 3. Clasificar las 120 derivaciones.
    for _, fila in derivaciones.iterrows():

        identificador = fila["derivacion_id"]
        texto = fila["texto_anonimizado"]

        # El respaldo se controla individualmente.
        respaldo_fila = respaldo_general

        if respaldo_fila:

            prediccion = {
                "especialidad": baseline_especialidad(texto),
                "urgencia": baseline_urgencia(texto),
                "confianza_especialidad": 0.0,
                "confianza_urgencia": 0.0
            }

        else:

            try:
                prediccion = clasificador.predecir(texto)

            except Exception as error:
                print(f"Error en {identificador}: {error}")
                print("Se aplicará baseline para esta derivación.")

                prediccion = {
                    "especialidad": baseline_especialidad(texto),
                    "urgencia": baseline_urgencia(texto),
                    "confianza_especialidad": 0.0,
                    "confianza_urgencia": 0.0
                }

                respaldo_fila = True

        # 4. Aplicar controles de seguridad.
        control = aplicar_control_seguridad(
            texto,
            prediccion
        )

        confianza = min(
            prediccion["confianza_especialidad"],
            prediccion["confianza_urgencia"]
        )

        explicacion = crear_explicacion(
            texto,
            control["motivo_control"],
            respaldo_fila
        )

        resultados.append({
            "derivacion_id": identificador,
            "especialidad": control["especialidad"],
            "urgencia": control["urgencia"],
            "explicacion": explicacion,
            "confianza": round(float(confianza), 3),
            "revision_humana": control["revision_humana"]
        })

    # 5. Generar archivo CSV.
    salida = pd.DataFrame(resultados)

    columnas = [
        "derivacion_id",
        "especialidad",
        "urgencia",
        "explicacion",
        "confianza",
        "revision_humana"
    ]

    salida = salida[columnas]

    ruta = carpeta_salida / "derivaciones_clasificadas.csv"

    salida.to_csv(
        ruta,
        index=False,
        encoding="utf-8-sig"
    )

    # 6. Mostrar resumen.
    print("\nProceso terminado.")
    print("Total de derivaciones:", len(salida))

    print("\nDistribución de urgencias:")
    print(salida["urgencia"].value_counts())

    print("\nDerivaciones que requieren revisión humana:")
    print(salida["revision_humana"].value_counts())

    print("\nPrimeras cinco derivaciones:")
    print(salida.head().to_string(index=False))

    print("\nArchivo generado:", ruta)


if __name__ == "__main__":
    ejecutar()

