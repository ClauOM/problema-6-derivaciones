
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


ESPECIALIDADES = [
    "Cardiología",
    "Traumatología",
    "Dermatología",
    "Gastroenterología",
    "Salud mental",
    "Otra"
]

URGENCIAS = [
    "Urgente",
    "Preferente",
    "Regular"
]


class ClasificadorDerivaciones:
    """
    Clasificador local de especialidad y urgencia.
    Utiliza TF-IDF y regresión logística.
    """

    def __init__(self):
        self.modelo_especialidad = self._crear_modelo()
        self.modelo_urgencia = self._crear_modelo()
        self.entrenado = False

    @staticmethod
    def _crear_modelo():
        return Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True
                )
            ),
            (
                "clasificador",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ])

    def entrenar(
        self,
        derivaciones: pd.DataFrame,
        etiquetas: pd.DataFrame,
        columna_texto: str = "texto_anonimizado"
    ):
        """
        Entrena dos modelos usando las 40 derivaciones etiquetadas.
        El texto debe estar anonimizado previamente.
        """

        if columna_texto not in derivaciones.columns:
            raise ValueError(
                f"No se encontró la columna {columna_texto}"
            )

        datos = derivaciones.merge(
            etiquetas,
            on="derivacion_id",
            how="inner",
            validate="one_to_one"
        )

        datos = datos.dropna(
            subset=[columna_texto, "especialidad", "urgencia"]
        )

        if datos.empty:
            raise ValueError("No hay datos para entrenar.")

        if not datos["especialidad"].isin(ESPECIALIDADES).all():
            raise ValueError("Hay especialidades no permitidas.")

        if not datos["urgencia"].isin(URGENCIAS).all():
            raise ValueError("Hay categorías de urgencia no permitidas.")

        textos = datos[columna_texto].astype(str)

        self.modelo_especialidad.fit(
            textos,
            datos["especialidad"]
        )

        self.modelo_urgencia.fit(
            textos,
            datos["urgencia"]
        )

        self.entrenado = True

        return len(datos)

    def predecir(self, texto: str):
        """
        Predice especialidad y urgencia.
        Devuelve también la confianza de cada predicción.
        """

        if not self.entrenado:
            raise RuntimeError(
                "Primero debes entrenar el clasificador."
            )

        if not isinstance(texto, str) or not texto.strip():
            raise ValueError("El texto de la derivación está vacío.")

        texto = [texto]

        especialidad = self.modelo_especialidad.predict(texto)[0]
        urgencia = self.modelo_urgencia.predict(texto)[0]

        confianza_especialidad = float(
            self.modelo_especialidad.predict_proba(texto).max()
        )

        confianza_urgencia = float(
            self.modelo_urgencia.predict_proba(texto).max()
        )

        return {
            "especialidad": especialidad,
            "urgencia": urgencia,
            "confianza_especialidad": round(
                confianza_especialidad, 3
            ),
            "confianza_urgencia": round(
                confianza_urgencia, 3
            )
        }
