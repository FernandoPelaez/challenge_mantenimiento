# Sistema predictivo de mantenimiento industrial

Challenge Lab P3 · ISOF CLASS

Aplicación web de mantenimiento predictivo industrial que utiliza Machine Learning para clasificar el estado operativo de maquinaria mediante lecturas de sensores e inteligencia artificial generativa para elaborar dictámenes de monitoreo y órdenes de trabajo.

El sistema utiliza Random Forest, Streamlit y Groq API, bajo una arquitectura modular que separa el entrenamiento, la inferencia, la integración de inteligencia artificial, la presentación y la navegación.

## Enlaces del proyecto

- Aplicación: [Streamlit Community Cloud](https://challenge-mantenimiento.streamlit.app)
- Repositorio: [GitHub](https://github.com/FernandoPelaez/challenge_mantenimiento)

## Características principales

- Clasificación predictiva mediante Random Forest.
- Monitoreo interactivo de cuatro variables de telemetría.
- Clasificación en tres niveles de severidad.
- Visualización de probabilidades por estado.
- Generación de dictámenes mediante Groq API.
- Generación de órdenes de trabajo preventivas y urgentes.
- Asignación de folios a las órdenes de trabajo.
- Navegación independiente entre inicio y resultados.
- Conservación de las lecturas durante la sesión.
- Diseño responsive para computadoras, tabletas y móviles.
- Manejo de excepciones y tolerancia a fallos de la API.
- Protección de credenciales mediante Streamlit Secrets.
- Pruebas automatizadas de modelo, integración e interfaz.

## Tecnologías utilizadas

| Tecnología | Responsabilidad |
| --- | --- |
| Python 3.14 | Lenguaje de programación |
| Pandas | Procesamiento y limpieza de datos |
| NumPy | Operaciones numéricas |
| Scikit-learn | Entrenamiento e inferencia del modelo |
| Joblib | Serialización del modelo entrenado |
| Streamlit | Interfaz web y navegación |
| Groq API | Generación de documentos técnicos |
| CSS | Diseño responsive |
| Unittest | Pruebas automatizadas |
| Git y GitHub | Control de versiones |
| Streamlit Community Cloud | Despliegue de la aplicación |

## Estructura del proyecto

```text
challenge_mantenimiento/
├── .streamlit/
│   ├── config.toml
│   └── secrets.example.toml
├── assets/
│   └── estilos.css
├── mantenimiento/
│   ├── __init__.py
│   ├── dominio.py
│   ├── groq_service.py
│   ├── interfaz.py
│   └── modelo.py
├── tests/
│   ├── test_groq.py
│   ├── test_interfaz.py
│   └── test_modelo.py
├── vistas/
│   ├── inicio.py
│   └── resultado.py
├── .gitignore
├── app.py
├── entrenar.py
├── modelo_mantenimiento.pkl
├── requirements.txt
├── sensores_planta.csv
└── README.md
```

## Arquitectura y responsabilidades

| Archivo | Responsabilidad |
| --- | --- |
| `app.py` | Configuración global, carga de estilos y navegación. |
| `entrenar.py` | Limpieza, entrenamiento, evaluación y exportación del modelo. |
| `dominio.py` | Entidades, estados operativos y validaciones. |
| `modelo.py` | Carga del modelo entrenado e inferencia predictiva. |
| `groq_service.py` | Comunicación con Groq y generación de documentos. |
| `interfaz.py` | Componentes visuales y gestión del estado de sesión. |
| `inicio.py` | Pantalla principal de telemetría y diagnóstico. |
| `resultado.py` | Visualización independiente del documento generado. |
| `estilos.css` | Distribución visual y adaptación a diferentes pantallas. |
| `config.toml` | Configuración del tema y comportamiento de Streamlit. |
| `tests/` | Pruebas automatizadas del sistema. |

## 1. Instalación y configuración local

### Requisitos

- Python 3.14.
- Git.
- Visual Studio Code.
- Una API Key de Groq.

Clonar el repositorio:

```bash
git clone https://github.com/FernandoPelaez/challenge_mantenimiento.git
cd challenge_mantenimiento
```

Crear el entorno virtual:

```bash
python -m venv .venv
```

Activar el entorno virtual en Windows mediante Git Bash:

```bash
source .venv/Scripts/activate
```

En Linux o macOS:

```bash
source .venv/bin/activate
```

Instalar las dependencias:

```bash
python -m pip install --only-binary=:all: -r requirements.txt
```

Las versiones de las dependencias se encuentran especificadas en `requirements.txt` para mantener la compatibilidad del entorno.

## 2. Configuración de Groq API

Crear una API Key desde [GroqCloud](https://console.groq.com/keys).

Copiar la plantilla de configuración:

```bash
cp .streamlit/secrets.example.toml .streamlit/secrets.toml
```

Configurar la credencial dentro de `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "TU_API_KEY"
```

El archivo de credenciales está excluido del repositorio mediante `.gitignore`.

No almacenar credenciales reales en el código fuente, documentación ni archivos públicos.

## 3. Dataset y entrenamiento del modelo

El dataset `sensores_planta.csv` contiene 30 registros distribuidos de manera equilibrada.

| Estado | Clasificación | Registros |
| --- | --- | ---: |
| 0 | Operación normal | 10 |
| 1 | Mantenimiento preventivo | 10 |
| 2 | Fallo crítico | 10 |
| | Total | 30 |

Se conservaron los 24 registros originales proporcionados en la actividad y se añadieron seis registros sintéticos, dos por cada estado.

### Variables de entrada

| Variable | Descripción | Unidad |
| --- | --- | --- |
| `temperatura_c` | Temperatura de la maquinaria | °C |
| `vibracion_mms` | Nivel de vibración | mm/s |
| `horas_operacion` | Tiempo acumulado de funcionamiento | Horas |
| `presion_psi` | Presión de operación | PSI |

La variable objetivo es `estado`, que representa el nivel de severidad.

### Entrenamiento

Ejecutar:

```bash
python entrenar.py
```

El proceso realiza las siguientes operaciones:

1. Carga del dataset.
2. Limpieza y validación de registros.
3. División estratificada de los datos.
4. Entrenamiento de Random Forest con 100 árboles.
5. Evaluación mediante `accuracy_score`.
6. Exportación del modelo mediante Joblib.

### Resultados del entrenamiento

```text
Registros válidos: 30
Distribución por estado: {0: 10, 1: 10, 2: 10}
Entrenamiento: 24 | Prueba: 6
Precisión del modelo (Accuracy): 100.00%
Modelo exportado: modelo_mantenimiento.pkl
```

| Indicador | Resultado |
| --- | --- |
| Algoritmo | Random Forest |
| Número de árboles | 100 |
| Semilla aleatoria | 42 |
| Datos de entrenamiento | 80 % |
| Datos de prueba | 20 % |
| Accuracy requerido | 80 % |
| Accuracy obtenido | 100 % |

El accuracy obtenido corresponde a seis muestras de prueba de un dataset sintético y no garantiza el mismo rendimiento en condiciones industriales reales.

## 4. Ejecución de la aplicación

Iniciar Streamlit:

```bash
python -m streamlit run app.py
```

Acceder desde el navegador:

```text
http://localhost:8501
```

La aplicación utiliza el modelo previamente entrenado y no requiere ejecutar nuevamente el entrenamiento para realizar predicciones.

## 5. Funcionamiento del sistema

### Pantalla de inicio

La pantalla principal permite:

- Modificar las cuatro lecturas de sensores.
- Consultar las métricas de telemetría.
- Visualizar el diagnóstico predictivo.
- Consultar las probabilidades de clasificación.
- Solicitar un dictamen o una orden de trabajo.

### Pantalla de resultados

Después de generar correctamente un documento mediante Groq, la aplicación navega a una pantalla independiente.

Dependiendo del estado operativo, presenta un dictamen de monitoreo o una orden de trabajo con los siguientes elementos:

- Folio.
- Diagnóstico.
- Tres acciones técnicas.
- Equipo de protección personal (EPP).
- Modelo de inteligencia artificial utilizado.

El botón **Volver al inicio** permite regresar a la pantalla principal conservando las lecturas de los sensores durante la sesión.

### Estados operativos

| Estado | Clasificación | Alerta | Documento |
| --- | --- | --- | --- |
| 0 | Operación normal | Verde | Dictamen de monitoreo |
| 1 | Mantenimiento preventivo | Amarilla | Orden preventiva |
| 2 | Fallo crítico | Roja | Orden urgente |

## 6. Integración con inteligencia artificial

El sistema utiliza Groq API para generar documentos técnicos a partir de las lecturas de sensores y el diagnóstico obtenido mediante Random Forest.

La selección del modelo de inteligencia artificial se realiza dinámicamente mediante `client.models.list()`.

La integración contempla:

- Identificación de modelos de chat disponibles.
- Generación de documentos según el estado operativo.
- Validación de las respuestas.
- Manejo de errores de autenticación.
- Manejo de límites de peticiones.
- Selección alternativa cuando un modelo deja de estar disponible.

Si Groq presenta un error, la aplicación conserva el diagnóstico predictivo y muestra una advertencia sin interrumpir su funcionamiento.

## 7. Diseño responsive

La interfaz está adaptada a diferentes tamaños de pantalla mediante componentes nativos de Streamlit y una hoja de estilos CSS independiente.

El diseño contempla:

- Tarjetas de telemetría adaptables.
- Distribución dinámica de columnas.
- Botones compactos y adecuados para pantallas táctiles.
- Tipografía y espaciados adaptativos.
- Barra lateral plegable.
- Visualización de documentos en pantallas de tamaño reducido.

La aplicación fue probada manualmente en computadora y dispositivo móvil.

## 8. Pruebas automatizadas

Ejecutar la suite de pruebas:

```bash
python -m unittest discover -s tests -v
```

### Resultados

| Categoría | Pruebas | Aprobadas |
| --- | ---: | ---: |
| Machine Learning | 6 | 6 |
| Integración con Groq | 10 | 10 |
| Interfaz | 3 | 3 |
| Total | 19 | 19 |

Resultado de ejecución:

```text
Ran 19 tests in 1.056s

OK
```

Las pruebas de integración utilizan respuestas simuladas de Groq. Las pruebas de interfaz utilizan AppTest y simulan la navegación entre pantallas.

No se requiere una API Key real para ejecutar la suite automatizada.

### Matriz de evaluación

| Escenario | Temperatura | Vibración | Horas | Presión | Estado esperado |
| --- | ---: | ---: | ---: | ---: | --- |
| Operación estable | 60 | 1.5 | 300 | 92 | 0 |
| Desgaste preventivo | 80 | 4.5 | 2000 | 116 | 1 |
| Sobrecarga crítica | 98 | 8.8 | 4000 | 146 | 2 |

Los tres escenarios fueron aprobados mediante pruebas automatizadas con los valores establecidos en la matriz.

También se verificó la inferencia independiente del dataset, la generación real de documentos mediante Groq y la resiliencia de la aplicación ante una API Key inválida.

## 9. Seguridad

El proyecto implementa las siguientes medidas:

- Almacenamiento de credenciales mediante Streamlit Secrets.
- Exclusión de información privada mediante `.gitignore`.
- Validación de las lecturas de sensores.
- Manejo controlado de excepciones.
- Separación de la inferencia y los servicios externos.
- Invalidación de documentos cuando cambian las lecturas.
- Exclusión de entornos virtuales, cachés y archivos temporales.

El modelo serializado debe proceder únicamente de una fuente confiable. No se deben cargar archivos `.pkl` de procedencia desconocida.

## 10. Despliegue

La aplicación se encuentra publicada en Streamlit Community Cloud mediante la integración con GitHub.

| Configuración | Valor |
| --- | --- |
| Repositorio | FernandoPelaez/challenge_mantenimiento |
| Rama | main |
| Archivo principal | app.py |
| Plataforma | Streamlit Community Cloud |
| Credenciales | Streamlit Secrets |

Aplicación desplegada:

https://challenge-mantenimiento.streamlit.app

## 11. Evidencias de la actividad

- [x] Repositorio público en GitHub.
- [x] Aplicación desplegada en Streamlit Community Cloud.
- [x] Captura del entrenamiento y accuracy obtenido.
- [x] Captura de una orden de trabajo generada.
- [x] Ejecución de las pruebas automatizadas.
- [x] Verificación de funcionamiento en dispositivos móviles.

## Alcance académico

Este proyecto fue desarrollado como parte del Challenge Lab P3 de ISOF CLASS.

Los datos utilizados son sintéticos y los resultados no constituyen una validación industrial. Los documentos generados mediante inteligencia artificial son orientativos y requieren revisión por personal autorizado.

El sistema no debe utilizarse para controlar maquinaria ni sustituir procedimientos industriales certificados de mantenimiento y seguridad.

## Documentación oficial

- [Python](https://docs.python.org/3/)
- [Scikit-learn](https://scikit-learn.org/stable/)
- [Pandas](https://pandas.pydata.org/docs/)
- [Streamlit](https://docs.streamlit.io/)
- [Groq API](https://console.groq.com/docs/)
- [GitHub](https://docs.github.com/)