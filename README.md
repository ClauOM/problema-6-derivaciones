# Problema 6: Derivaciones — Clasificación y priorización con IA

## 1. Descripción del proyecto

Este proyecto desarrolla un componente de apoyo para clasificar y priorizar derivaciones clínicas provenientes de atención primaria.

El sistema procesa el texto de cada derivación y propone:

- **Especialidad:** Cardiología, Traumatología, Dermatología, Gastroenterología, Salud mental u Otra.
- **Urgencia:** Urgente, Preferente o Regular.
- **Explicación:** evidencia clínica identificada en el texto.
- **Confianza:** nivel de confianza de la predicción.
- **Revisión humana:** indica si el caso requiere evaluación por un profesional.

El sistema es una herramienta de apoyo y no reemplaza el criterio clínico ni la evaluación de los profesionales de salud.

## 2. Tecnologías utilizadas

- Python 3.
- Pandas: lectura y procesamiento de datos.
- Scikit-learn: entrenamiento y evaluación del modelo.
- TF-IDF: representación numérica de los textos.
- Logistic Regression: clasificación de especialidad y urgencia.
- Expresiones regulares: detección y anonimización de datos personales.

Se implementaron dos modelos independientes de aprendizaje automático: uno para predecir la especialidad y otro para estimar la urgencia.

## 3. Estructura del proyecto

```text
problema-6-derivaciones/
│
├── data/
│   ├── derivaciones.csv
│   ├── etiquetas.csv
│   ├── guia_urgencia.md
│   ├── formato_salida.md
│   └── LEEME.txt
│
├── src/
│   ├── __init__.py
│   ├── scrubber.py
│   ├── classifier.py
│   ├── safety_guard.py
│   └── evaluate.py
│
├── outputs/
│   ├── evaluacion.csv
│   └── derivaciones_clasificadas.csv
│
├── run.py
├── requirements.txt
├── README.md
├── test_scrubber.py
├── test_classifier.py
├── test_safety_guard.py
├── test_urgencias.py
└── test_salida.py
```

## 4. Funcionamiento del sistema

El procesamiento se realiza mediante las siguientes etapas:

1. **Lectura de datos:** se cargan las derivaciones clínicas desde el archivo CSV.
2. **Anonimización:** se identifican y ocultan datos personales, como teléfonos, correos electrónicos y RUT.
3. **Clasificación:** se utilizan modelos TF-IDF y Logistic Regression para proponer especialidad y urgencia.
4. **Control de seguridad:** se revisan señales de alarma clínicas y niveles de confianza.
5. **Revisión humana:** los casos con señales de alarma o confianza insuficiente quedan marcados para revisión profesional.
6. **Generación de resultados:** se guarda un archivo CSV con las predicciones y sus explicaciones.

## 5. Evaluación del modelo

La evaluación se realizó utilizando las 40 derivaciones que cuentan con etiquetas conocidas.

Se utilizó validación cruzada estratificada de 5 particiones (`StratifiedKFold`), mediante `cross_val_predict`, para obtener predicciones fuera de muestra.

Se comparó el modelo de aprendizaje automático con un baseline basado en palabras clave.

### Resultados obtenidos

| Tarea | Métrica | Modelo ML | Baseline |
|---|---|---:|---:|
| Especialidad | Accuracy | 0.225 | 0.575 |
| Especialidad | F1 macro | 0.201 | 0.606 |
| Urgencia | Accuracy | 0.450 | 0.550 |
| Urgencia | F1 macro | 0.394 | 0.467 |

### Análisis de resultados

El baseline basado en palabras clave obtuvo mejores resultados que el modelo de aprendizaje automático en ambas tareas.

Esto evidencia que el conjunto de datos etiquetados es reducido y que el modelo ML presenta dificultades para generalizar correctamente las características clínicas de las derivaciones.

Por esta razón, los resultados no justifican utilizar las predicciones automáticas como decisiones clínicas definitivas. Se incorporaron controles de seguridad y revisión humana para reducir los riesgos asociados a una clasificación incorrecta.

## 6. Análisis de errores

Durante la evaluación se identificaron seis casos en que el modelo ML clasificó como Regular una derivación cuya urgencia real era Urgente.

Se destacan los siguientes tres casos:

### Caso 1: DER-006 — Gastroenterología

**Evidencia:** vómitos con sangre y dolor abdominal intenso.

**Error:** el modelo clasificó la urgencia como Regular, aunque la etiqueta real era Urgente.

**Análisis:** el modelo no reconoció adecuadamente la importancia clínica de la presencia de sangre en los vómitos y su asociación con dolor abdominal intenso.

### Caso 2: DER-040 — Cardiología

**Evidencia:** dolor torácico opresivo en reposo, acompañado de sudoración y náuseas.

**Error:** el modelo clasificó la urgencia como Regular, aunque la etiqueta real era Urgente.

**Análisis:** la clasificación demuestra que el modelo puede no reconocer combinaciones de síntomas que constituyen señales de alarma cardiovascular.

### Caso 3: DER-050 — Salud mental

**Evidencia:** ideas de quitarse la vida con un plan definido para esa semana.

**Error:** el modelo clasificó la urgencia como Regular, aunque la etiqueta real era Urgente.

**Análisis:** el modelo no identificó correctamente la gravedad de las ideas suicidas acompañadas de un plan definido, lo que evidencia la necesidad de controles específicos de seguridad.

### Conclusión del análisis de errores

Los errores identificados muestran que una clasificación basada únicamente en aprendizaje automático puede ser insuficiente para reconocer situaciones clínicas de alto riesgo.

Por ello, el sistema incorpora un control de seguridad basado en reglas clínicas y una marca de revisión humana.

## 7. Seguridad y protección de datos

Se implementaron medidas para reducir riesgos:

- Anonimización de datos personales antes del procesamiento.
- No se incluyen teléfonos, correos electrónicos ni RUT en el archivo de resultados.
- Se utilizan categorías cerradas de especialidad y urgencia.
- Se identifican señales de alarma mediante reglas de seguridad.
- Los casos con confianza insuficiente se marcan para revisión humana.
- Las explicaciones se generan utilizando evidencia del texto de la derivación.
- Las explicaciones tienen un máximo de 30 palabras.

El modelo funciona localmente mediante Python y Scikit-learn; no requiere enviar las derivaciones a una API externa de inteligencia artificial.

## 8. Control de seguridad y respaldo

El sistema incorpora un módulo de control de seguridad (`safety_guard.py`) que revisa señales de alarma y la confianza de las predicciones.

Cuando identifica una señal de alarma, establece la urgencia como Urgente y marca el caso para revisión humana.

También se contempla un mecanismo de respaldo basado en reglas simples cuando el modelo no puede entrenarse o realizar una predicción.

Este respaldo permite mantener una respuesta del sistema, pero no reemplaza la evaluación profesional.

## 9. Archivos de salida

El sistema genera dos archivos principales:

- `outputs/evaluacion.csv`: contiene las etiquetas reales, las predicciones del modelo ML y las predicciones del baseline para los casos evaluados.
- `outputs/derivaciones_clasificadas.csv`: contiene las predicciones finales para las derivaciones procesadas, incluyendo especialidad, urgencia, explicación, confianza y marca de revisión humana.

## 10. Instalación y ejecución

Crear y activar un entorno virtual:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Instalar las dependencias:

```powershell
pip install -r requirements.txt
```

Ejecutar la clasificación:

```powershell
python run.py
```

Ejecutar la evaluación:

```powershell
python -m src.evaluate
```

## 11. Limitaciones y mejoras futuras

- El conjunto de entrenamiento etiquetado contiene solo 40 derivaciones, lo que limita la capacidad de generalización.
- El modelo ML obtuvo resultados inferiores al baseline de palabras clave.
- La detección de señales de alarma mediante reglas depende de las expresiones presentes en el texto.
- Es necesario ampliar y diversificar los datos etiquetados para mejorar el desempeño.
- Se recomienda evaluar el sistema con profesionales de salud y utilizar revisión humana antes de adoptar cualquier decisión clínica.

## 12. Conclusión

El proyecto implementa un componente de apoyo para clasificar y priorizar derivaciones clínicas mediante técnicas de procesamiento de lenguaje natural y aprendizaje automático.

La evaluación permitió identificar limitaciones del modelo y evidenció la importancia de complementar las predicciones con reglas de seguridad, anonimización y revisión humana.

El sistema entrega propuestas de clasificación y priorización, pero la decisión final debe permanecer siempre en manos de los profesionales de salud.