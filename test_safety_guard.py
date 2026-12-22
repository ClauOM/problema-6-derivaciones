
from src.safety_guard import aplicar_control_seguridad


prediccion = {
    "especialidad": "Cardiología",
    "urgencia": "Regular",
    "confianza_especialidad": 0.85,
    "confianza_urgencia": 0.90
}

# Caso 1: señal de alarma.
texto_urgente = (
    "Paciente presenta dolor de pecho opresivo "
    "acompañado de falta de aire."
)

resultado = aplicar_control_seguridad(
    texto_urgente,
    prediccion
)

print("CASO 1: Señal de alarma")
print(resultado)

assert resultado["urgencia"] == "Urgente"


# Caso 2: síntoma expresamente negado.
texto_negado = (
    "Paciente refiere molestias leves, "
    "sin dolor de pecho ni falta de aire."
)

resultado = aplicar_control_seguridad(
    texto_negado,
    prediccion
)

print("\nCASO 2: Síntoma negado")
print(resultado)

assert resultado["urgencia"] == "Regular"


# Caso 3: confianza insuficiente.
prediccion_dudosa = prediccion.copy()
prediccion_dudosa["confianza_urgencia"] = 0.30

resultado = aplicar_control_seguridad(
    texto_negado,
    prediccion_dudosa
)

print("\nCASO 3: Baja confianza")
print(resultado)

assert resultado["urgencia"] == "Regular"
assert resultado["revision_humana"] is True

print("\nPRUEBAS DE SEGURIDAD SUPERADAS")
