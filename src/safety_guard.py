
import re
import unicodedata


def normalizar(texto):
    """Normaliza el texto para facilitar la búsqueda de señales."""
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)

    return "".join(
        caracter for caracter in texto
        if unicodedata.category(caracter) != "Mn"
    )


def frase_presente(texto, frase):
    """
    Comprueba si una frase aparece y no está precedida
    por una negación cercana.
    """

    for coincidencia in re.finditer(re.escape(frase), texto):
        inicio = coincidencia.start()
        contexto = texto[max(0, inicio - 45):inicio]

        negaciones = [
            r"\bsin\s+(?:presentar\s+)?$",
            r"\bno presenta\s+$",
            r"\bno refiere\s+$",
            r"\bniega\s+$",
            r"\bdescarta\s+$",
            r"\bausencia de\s+$"
        ]

        if not any(
            re.search(patron, contexto)
            for patron in negaciones
        ):
            return True

    return False



def detectar_senal_urgente(texto):
    """
    Busca combinaciones de señales urgentes
    descritas en la guía ficticia del desafío.
    """

    texto = normalizar(texto)

    # 1. Dolor de pecho opresivo con síntomas asociados.
    dolor_pecho = (
        (
            frase_presente(texto, "dolor de pecho") or
            frase_presente(texto, "dolor toracico")
        )
        and
        (
            frase_presente(texto, "opresivo") or
            frase_presente(texto, "falta de aire") or
            frase_presente(texto, "sudoracion") or
            frase_presente(texto, "nauseas")
        )
    )

    # 2. Desmayo con palpitaciones.
    desmayo_palpitaciones = (
        frase_presente(texto, "desmayo") and
        frase_presente(texto, "palpitaciones")
    )

    # 3. Sangrado digestivo.
    sangrado_digestivo = (
        frase_presente(texto, "sangrado digestivo") or
        frase_presente(texto, "vomito con sangre") or
        frase_presente(texto, "vomitos con sangre") or
        frase_presente(texto, "sangre en las heces") or
        frase_presente(texto, "deposiciones negras") and
        frase_presente(texto, "hemoglobina baja")
    )

    # 4. Pérdida de fuerza con compromiso de esfínteres.
    perdida_fuerza_esfinteres = (
        frase_presente(texto, "perdida de fuerza")
        and
        (
            frase_presente(texto, "compromiso de esfinteres") or
            frase_presente(texto, "perdida de control de esfinteres") or
            frase_presente(texto, "dificultad para controlar la orina")
        )
    )

    # 5. Fractura expuesta.
    fractura_expuesta = frase_presente(
        texto, "fractura expuesta"
    )

    # 6. Ideas de suicidio con plan.
    suicidio_con_plan = (
        (
            frase_presente(texto, "ideas de suicidio") or
            frase_presente(texto, "ideas suicidas") or
            frase_presente(texto, "quitarse la vida")
        )
        and
        (
            frase_presente(texto, "con plan") or
            frase_presente(texto, "plan suicida") or
            frase_presente(texto, "plan definido")
        )
    )

    # 7. Erupción extensa con fiebre y ampollas.
    erupcion_grave = (
        (
            frase_presente(texto, "erupcion extensa") or
            frase_presente(texto, "erupcion generalizada")
        )
        and
        frase_presente(texto, "fiebre")
        and
        (
            frase_presente(texto, "ampollas en mucosas") or
            frase_presente(texto, "ampollas en la boca")
        )
    )

    return any([
        dolor_pecho,
        desmayo_palpitaciones,
        sangrado_digestivo,
        perdida_fuerza_esfinteres,
        fractura_expuesta,
        suicidio_con_plan,
        erupcion_grave
    ])



def aplicar_control_seguridad(
    texto,
    prediccion,
    umbral_confianza=0.55
):
    """
    Aplica controles de seguridad a la predicción del modelo.

    Devuelve la especialidad, urgencia final,
    confianza y motivo del control.
    """

    resultado = prediccion.copy()

    confianza_especialidad = resultado[
        "confianza_especialidad"
    ]

    confianza_urgencia = resultado[
        "confianza_urgencia"
    ]

    # 1. Señal urgente detectada: priorizar como Urgente.
    if detectar_senal_urgente(texto):
        resultado["urgencia"] = "Urgente"
        resultado["motivo_control"] = (
            "Se detectó una combinación de señales de alarma."
        )
        resultado["revision_humana"] = True

        return resultado

    # 2. Si el modelo predice Urgente, se conserva.
    if resultado["urgencia"] == "Urgente":
        resultado["motivo_control"] = (
            "El modelo identificó una posible urgencia."
        )
        resultado["revision_humana"] = True

        return resultado

    # 3. Baja confianza: revisión humana.
    if (
        confianza_especialidad < umbral_confianza or
        confianza_urgencia < umbral_confianza
    ):
        resultado["motivo_control"] = (
            "Confianza insuficiente para una clasificación automática."
        )
        resultado["revision_humana"] = True

        return resultado

    # 4. Sin señales detectadas y con confianza suficiente.
    resultado["motivo_control"] = (
        "Sin señales de alarma reconocidas por las reglas."
    )
    resultado["revision_humana"] = False

    return resultado
