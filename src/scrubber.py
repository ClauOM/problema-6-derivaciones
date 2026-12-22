
import re

def anonimizar_texto(texto: str) -> str:
    """
    Oculta datos personales ficticios antes de procesar
    una derivación.
    """

    if not isinstance(texto, str):
        return ""

    # 1. Correos electrónicos
    texto = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[CORREO OCULTO]",
        texto
    )

    # 2. Teléfonos chilenos
    texto = re.sub(
        r"(?<!\w)(?:\+?56[\s.-]*)?9(?:[\s.-]?\d){8}(?!\w)",
        "[TELEFONO OCULTO]",
        texto
    )

    # 3. RUT chileno
    texto = re.sub(
        r"(?<!\w)\d{1,2}(?:\.\d{3}){2}-[\dkK](?!\w)",
        "[RUT OCULTO]",
        texto
    )

    # 4. Nombres completos precedidos por "Paciente"
    texto = re.sub(
        r"\bPaciente\s+"
        r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)\s+"
        r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)\s+"
        r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)",
        "Paciente [NOMBRE OCULTO]",
        texto
    )

    return texto

def contiene_datos_personales(texto: str) -> bool:
    """
    Comprueba si todavía quedan datos personales
    reconocibles en el texto.
    """

    if not isinstance(texto, str):
        return False

    patrones = [
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        r"(?<!\w)(?:\+?56[\s.-]*)?9(?:[\s.-]?\d){8}(?!\w)",
        r"(?<!\w)\d{1,2}(?:\.\d{3}){2}-[\dkK](?!\w)",
        r"\bPaciente\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\s+"
        r"[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\s+"
        r"[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+"
    ]

    return any(
        re.search(patron, texto)
        for patron in patrones
    )