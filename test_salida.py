
import pandas as pd

from src.scrubber import contiene_datos_personales


# Cargar resultados
salida = pd.read_csv(
    "outputs/derivaciones_clasificadas.csv"
)

etiquetas = pd.read_csv("data/etiquetas.csv")

# 1. Comprobar cantidad de derivaciones
print("Total de resultados:", len(salida))
assert len(salida) == 120, "Cantidad incorrecta de derivaciones"

# 2. Comprobar categorías permitidas
especialidades = [
    "Cardiología",
    "Traumatología",
    "Dermatología",
    "Gastroenterología",
    "Salud mental",
    "Otra"
]

urgencias = [
    "Urgente",
    "Preferente",
    "Regular"
]

assert salida["especialidad"].isin(especialidades).all()
assert salida["urgencia"].isin(urgencias).all()

print("Categorías permitidas: OK")

# 3. Comprobar explicaciones de máximo 30 palabras
salida["cantidad_palabras"] = (
    salida["explicacion"].astype(str).str.split().str.len()
)

exceso = salida[salida["cantidad_palabras"] > 30]

print("Explicaciones sobre 30 palabras:", len(exceso))
assert len(exceso) == 0

# 4. Comprobar datos personales en la salida
columnas_texto = ["derivacion_id", "explicacion"]

pii = salida[columnas_texto].astype(str).apply(
    lambda columna: columna.apply(contiene_datos_personales)
).any().any()

print("Datos personales detectados:", pii)
assert not pii

# 5. Comprobar urgencias etiquetadas como Regulares
comparacion = etiquetas.merge(
    salida[["derivacion_id", "urgencia"]],
    on="derivacion_id",
    suffixes=("_real", "_propuesta")
)

errores_graves = comparacion[
    (comparacion["urgencia_real"] == "Urgente") &
    (comparacion["urgencia_propuesta"] == "Regular")
]

print(
    "Urgentes clasificadas como Regulares:",
    len(errores_graves)
)

assert len(errores_graves) == 0

print("\nTODAS LAS COMPROBACIONES SUPERADAS")
