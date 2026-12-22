
import pandas as pd

from src.scrubber import anonimizar_texto
from src.classifier import ClasificadorDerivaciones


# Cargar archivos
derivaciones = pd.read_csv("data/derivaciones.csv")
etiquetas = pd.read_csv("data/etiquetas.csv")

# Anonimizar antes de entrenar
derivaciones["texto_anonimizado"] = (
    derivaciones["texto"].apply(anonimizar_texto)
)

# Crear y entrenar el clasificador
clasificador = ClasificadorDerivaciones()

total = clasificador.entrenar(
    derivaciones,
    etiquetas
)

print("Entrenamiento completado.")
print("Derivaciones utilizadas:", total)

# Probar una predicción
muestra = derivaciones.merge(
    etiquetas,
    on="derivacion_id"
).iloc[0]

resultado = clasificador.predecir(
    muestra["texto_anonimizado"]
)

print("\nDerivación de prueba:", muestra["derivacion_id"])
print("Especialidad real:", muestra["especialidad"])
print("Urgencia real:", muestra["urgencia"])

print("\nPredicción del modelo:")
for clave, valor in resultado.items():
    print(f"{clave}: {valor}")
