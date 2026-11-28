"""Pantalla principal del sistema de mantenimiento predictivo."""

import streamlit as st
from sklearn.ensemble import RandomForestClassifier

from mantenimiento.interfaz import (
    mostrar_controles,
    mostrar_diagnostico,
    mostrar_documento,
    mostrar_metricas,
)
from mantenimiento.modelo import cargar_modelo, predecir


@st.cache_resource
def obtener_modelo() -> RandomForestClassifier:
    """Reutiliza el modelo entrenado entre ejecuciones."""
    return cargar_modelo()


def mostrar_inicio() -> None:
    """Presenta la telemetría y el diagnóstico predictivo."""
    st.title("Sistema predictivo de mantenimiento industrial")

    st.write(
        "Análisis de telemetría con Random Forest y generación "
        "de documentos técnicos con Groq."
    )

    st.caption(
        "Challenge Lab · ISOF CLASS · Simulación académica, "
        "no apta para decisiones operativas reales."
    )

    # Captura y presentación de las lecturas de los sensores.
    lecturas = mostrar_controles()
    mostrar_metricas(lecturas)
    st.divider()

    # Ejecuta la inferencia utilizando el modelo entrenado.
    try:
        diagnostico = predecir(obtener_modelo(), lecturas)
    except Exception:
        st.error(
            "No se pudo utilizar el modelo entrenado. Comprueba el archivo "
            "modelo_mantenimiento.pkl y las versiones de las dependencias."
        )
        st.stop()

    # Presenta el diagnóstico y habilita la generación del documento.
    mostrar_diagnostico(diagnostico)
    st.divider()
    mostrar_documento(lecturas, diagnostico)


if __name__ == "__main__":
    mostrar_inicio()