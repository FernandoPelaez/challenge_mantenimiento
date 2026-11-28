# Sistema predictivo de mantenimiento industrial

Challenge Lab P3 · ISOF CLASS

Simulación académica de mantenimiento predictivo que clasifica la telemetría de maquinaria con Random Forest y genera dictámenes u órdenes de trabajo mediante Groq. El entrenamiento, la inferencia, la integración de IA y la presentación se mantienen separados.

> El dataset original contiene ejemplos sintéticos claramente separados. Los resultados de este laboratorio no acreditan capacidad predictiva en una planta real. Las órdenes generadas son orientativas y requieren revisión por personal autorizado. No usar este proyecto para controlar maquinaria ni tomar decisiones operativas de seguridad.

## Estructura del proyecto

```text
challenge_mantenimiento/
├── .streamlit/
│   ├── config.toml              # Tema y configuración de Streamlit
│   └── secrets.example.toml     # Plantilla pública sin credenciales
├── mantenimiento/
│   ├── __init__.py              # Paquete de la aplicación
│   ├── dominio.py               # Clases, lecturas y contrato de variables
│   ├── modelo.py                # Carga del modelo e inferencia independiente
│   ├── groq_service.py          # Selección de modelos y generación de órdenes
│   └── interfaz.py              # Componentes y estado de sesión del dashboard
├── tests/
│   ├── test_modelo.py           # Dataset, entrenamiento y casos de estrés
│   ├── test_groq.py             # Integración simulada y resiliencia
│   └── test_interfaz.py         # Pruebas de Streamlit con AppTest
├── .gitignore                   # Exclusión de credenciales y archivos locales
├── app.py                       # Punto de entrada y orquestación
├── entrenar.py                  # Entrenamiento y exportación de Random Forest
├── modelo_mantenimiento.pkl     # Modelo entrenado y evaluado
├── sensores_planta.csv          # 24 registros originales + 6 añadidos
├── requirements.txt             # Dependencias y versiones
└── README.md                    # Instalación, pruebas y despliegue
```

## 1. Preparar el entorno local

Requisitos: Python **3.13**, Git y VS Code. Extraer el ZIP en una carpeta local, fuera de OneDrive. Abrir una terminal en la raíz del proyecto, donde están `app.py` y `entrenar.py`.

En Windows (Git Bash):

```bash
py -3.13 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En PowerShell, sustituir la segunda instrucción por `.\.venv\Scripts\Activate.ps1`. En Linux o macOS, usar `python3.13 -m venv .venv` y `source .venv/bin/activate`.

Las dependencias científicas conservan las versiones utilizadas para generar el archivo `.pkl`. Utilizar el intérprete del entorno virtual en VS Code. Si se modifica la versión de scikit-learn, volver a entrenar el modelo antes de ejecutar la aplicación. No cargar archivos `.pkl` de terceros ni de procedencia desconocida.

## 2. Configurar Groq

Crear una API Key personal en [GroqCloud](https://console.groq.com/keys). Copiar la plantilla `.streamlit/secrets.example.toml` a `.streamlit/secrets.toml` y completar el valor:

```toml
GROQ_API_KEY = "TU_CLAVE_PERSONAL"
```

En Git Bash se puede copiar el archivo con:

```bash
cp .streamlit/secrets.example.toml .streamlit/secrets.toml
```

El archivo `secrets.toml` se excluye del repositorio mediante `.gitignore`. No colocar la clave en `app.py`, el README ni en la plantilla. Sin una clave válida, el modelo de ML sigue funcionando y se muestra un aviso al solicitar un documento de IA.

## 3. Entrenar el modelo

El ZIP contiene el modelo ya entrenado. Para reproducirlo y obtener la evidencia de la actividad:

```bash
python entrenar.py
```

Resultados obtenidos al construir el entregable:

```text
Registros válidos: 30
Distribución por estado: {0: 10, 1: 10, 2: 10}
Entrenamiento: 24 | Prueba: 6
Precisión del modelo (Accuracy): 100.00%
Modelo exportado: modelo_mantenimiento.pkl
```

Se usa una división estratificada 80/20, semilla 42 y Random Forest de 100 árboles. Se exporta el mismo modelo que se evaluó, siempre que supere el 80 % de accuracy. El accuracy del 100 % corresponde a solo seis muestras de prueba, no a datos de una planta real; no debe interpretarse como garantía de acierto futuro.

Los seis registros añadidos son sintéticos y mantienen dos nuevos ejemplos por estado. Los 24 originales se conservaron sin modificaciones.

## 4. Ejecutar el dashboard

```bash
python -m streamlit run app.py
```

Ajustar los cuatro controles de la barra lateral. Las métricas y el diagnóstico se actualizan automáticamente. Pulsar **Generar dictamen** o **Generar orden de trabajo** para solicitar a Groq el documento correspondiente. La solicitud explícita evita consumir peticiones por cada movimiento de un control; el contenido se genera automáticamente a partir del diagnóstico.

La app solo carga `modelo_mantenimiento.pkl`, no lee el CSV ni vuelve a entrenar. Para la IA consulta `client.models.list()` y prioriza modelos de chat; si un modelo devuelve un error de inexistencia, prueba otro candidato. Las órdenes preventivas y urgentes reciben un folio local y tres acciones técnicas numeradas. Una respuesta de Groq incompleta se reporta como error controlado, sin inventar información ni ocultar el diagnóstico de ML.

## 5. Ejecutar las pruebas

```bash
python -m unittest discover -s tests -v
```

La suite contiene 19 pruebas: 6 del modelo, 10 de Groq con cliente simulado y 3 de interfaz con AppTest. No se necesita una API Key real para ejecutarlas.

**Verificación realizada en el entorno de entrega:** 16 pruebas aprobadas y 3 omitidas por falta de Streamlit. Se comprobó la inferencia real de Random Forest y la lógica del cliente simulado de Groq. No fue posible instalar Streamlit ni Groq en ese entorno; deben instalarse y probarse localmente antes de publicar. No se realizó una llamada real a Groq.

### Matriz de evaluación del laboratorio

| Caso | Temperatura (°C) | Vibración (mm/s) | Horas | Presión (PSI) | Resultado obtenido en ML |
| --- | ---: | ---: | ---: | ---: | --- |
| Operación estable | 60 | 1.5 | 300 | 92 | Estado 0, 100 % |
| Desgaste preventivo | 80 | 4.5 | 2000 | 116 | Estado 1, 100 % |
| Sobrecarga crítica | 98 | 8.8 | 4000 | 146 | Estado 2, 100 % |

Pendiente de validación visual y con API real:

1. Estado 0: banner verde y dictamen breve de monitoreo.
2. Estado 1: banner amarillo y orden preventiva con folio, diagnóstico, tres acciones y EPP.
3. Estado 2: banner rojo y orden urgente con protocolo de paro seguro y EPP.
4. Desacoplamiento: detener el servidor, renombrar `sensores_planta.csv` temporalmente, volver a iniciar `app.py` y repetir las predicciones. Restaurar el nombre original al terminar. La inferencia sin CSV ya se comprobó con una copia aislada del modelo; esta prueba verifica la app completa.
5. Resiliencia: sustituir temporalmente la clave por un valor inválido y solicitar un documento. Debe mantenerse el diagnóstico y mostrarse un aviso. Restaurar la clave al terminar. Los errores 401 y 429 ya se probaron con un cliente simulado; no es necesario provocar deliberadamente el límite de peticiones real.

## 6. Publicar en GitHub

Crear un repositorio vacío en la cuenta personal de GitHub. Desde la raíz del proyecto:

```bash
git init
git add .
git status --short
```

Antes de crear el commit, confirmar que `secrets.toml` y `.venv/` no aparecen entre los archivos preparados, y que sí aparecen `sensores_planta.csv`, `modelo_mantenimiento.pkl`, `entrenar.py`, `app.py`, `requirements.txt` y el paquete `mantenimiento/`.

```bash
git commit -m "Implementar sistema de mantenimiento predictivo"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/TU_REPOSITORIO.git
git push -u origin main
```

Sustituir la URL de ejemplo por la del repositorio recién creado.

## 7. Desplegar en Streamlit Community Cloud

1. Iniciar sesión en [Streamlit Community Cloud](https://share.streamlit.io/) y conectar GitHub.
2. Crear una aplicación y elegir el repositorio, la rama `main` y `app.py` como archivo principal.
3. En **Advanced settings**, seleccionar Python **3.13** y configurar `GROQ_API_KEY` en **Secrets**, con formato TOML.
4. Guardar y desplegar. Comprobar los tres escenarios y verificar que la URL pública funciona.

Referencias oficiales: [Dependencias de Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [Despliegue](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) y [Modelos de Groq](https://console.groq.com/docs/models).

## 8. Evidencias pendientes para entregar

- [ ] Configurar la API Key personal.
- [ ] Instalar las dependencias y ejecutar las pruebas de interfaz.
- [ ] Probar las órdenes de trabajo con Groq real y completar la matriz visual.
- [ ] Capturar la terminal al ejecutar `python entrenar.py` mostrando el accuracy.
- [ ] Capturar una orden de trabajo generada en la aplicación.
- [ ] Publicar el repositorio de GitHub.
- [ ] Desplegar en Streamlit Cloud y verificar el acceso público.
- [ ] Entregar las dos URL y las dos capturas solicitadas por la docente.

No se incluyen credenciales, URL de ejemplo como evidencias reales ni capturas simuladas.
