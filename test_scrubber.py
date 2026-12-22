
import pandas as pd

from src.scrubber import (
    anonimizar_texto,
    contiene_datos_personales
)

# Leer derivaciones originales
df = pd.read_csv("data/derivaciones.csv")

# Anonimizar todos los textos
df["texto_anonimizado"] = df["texto"].apply(
    anonimizar_texto
)

# Comprobar si quedan datos personales
df["tiene_pii"] = df["texto_anonimizado"].apply(
    contiene_datos_personales
)

print("Total de derivaciones:", len(df))
print("Textos con datos personales restantes:",
      df["tiene_pii"].sum())

# Mostrar ejemplos que fueron modificados
modificados = df[df["texto"] != df["texto_anonimizado"]]

print("\nTextos anonimizados:")
for _, fila in modificados.iterrows():
    print("\n", fila["derivacion_id"])
    print(fila["texto_anonimizado"])

# Verificación final
assert df["tiene_pii"].sum() == 0, (
    "ERROR: todavía existen datos personales detectables"
)

print("\nPRUEBA SUPERADA: anonimización correcta")