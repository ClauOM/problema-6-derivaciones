
import pandas as pd

from src.safety_guard import detectar_senal_urgente

datos = pd.read_csv(
    "outputs/evaluacion.csv"
)

casos = [
    "DER-006",
    "DER-027",
    "DER-040",
    "DER-050",
    "DER-060",
    "DER-089"
]

for identificador in casos:
    fila = datos[
        datos["derivacion_id"] == identificador
    ].iloc[0]

    texto = fila["texto_anonimizado"]

    detectada = detectar_senal_urgente(texto)

    print(identificador, ":", detectada)

    assert detectada, (
        f"No se reconoció la señal de {identificador}"
    )

# Comprobar que una señal negada no active la alarma.
texto_negado = "Sin dolor de pecho ni falta de aire."

assert not detectar_senal_urgente(texto_negado)

print("\nPRUEBAS DE SEÑALES URGENTES SUPERADAS")
