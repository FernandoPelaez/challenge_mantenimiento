"""Componentes de presentación y estado de sesión del dashboard."""

import streamlit as st

from mantenimiento.dominio import Diagnostico, Estado, Lecturas
from mantenimiento.groq_service import ErrorGroq, generar_documento


NOMBRE_SECRETO_GROQ = "GROQ_API_KEY"


def mostrar_controles() -> Lecturas:
    """Recoge y conserva las mediciones de los sensores durante la sesión."""
    st.sidebar.header("Telemetría de sensores")
    st.sidebar.caption(
        "Ajusta las lecturas para simular el estado de la maquinaria."
    )

    # Recupera las últimas lecturas al regresar a la pantalla de inicio.
    lecturas_previas = st.session_state.get(
        "lecturas_sensores",
        Lecturas(60.0, 1.5, 300, 92.0),
    )

    st.session_state.setdefault("_temperatura", lecturas_previas.temperatura_c)
    st.session_state.setdefault("_vibracion", lecturas_previas.vibracion_mms)
    st.session_state.setdefault("_horas", lecturas_previas.horas_operacion)
    st.session_state.setdefault("_presion", lecturas_previas.presion_psi)

    temperatura = st.sidebar.slider(
        "Temperatura (°C)",
        min_value=0.0,
        max_value=150.0,
        step=0.1,
        key="_temperatura",
    )

    vibracion = st.sidebar.slider(
        "Vibración (mm/s)",
        min_value=0.0,
        max_value=20.0,
        step=0.1,
        key="_vibracion",
    )

    horas = st.sidebar.slider(
        "Horas de operación",
        min_value=0,
        max_value=10000,
        step=10,
        key="_horas",
    )

    presion = st.sidebar.slider(
        "Presión (PSI)",
        min_value=0.0,
        max_value=250.0,
        step=0.1,
        key="_presion",
    )

    # Almacena las lecturas independientemente del ciclo de vida de los controles.
    lecturas = Lecturas(temperatura, vibracion, horas, presion)
    st.session_state["lecturas_sensores"] = lecturas

    return lecturas


def mostrar_metricas(lecturas: Lecturas) -> None:
    """Presenta las métricas de los sensores en tarjetas adaptables."""
    st.subheader("Lecturas actuales")

    with st.container(key="metricas_sensores"):
        col1, col2, col3, col4 = st.columns(4, gap="small", border=True)

        col1.metric("Temperatura", f"{lecturas.temperatura_c:.1f} °C")
        col2.metric("Vibración", f"{lecturas.vibracion_mms:.1f} mm/s")
        col3.metric("Operación", f"{lecturas.horas_operacion} hrs")
        col4.metric("Presión", f"{lecturas.presion_psi:.1f} PSI")


def mostrar_diagnostico(diagnostico: Diagnostico) -> None:
    """Presenta la severidad y las probabilidades del modelo predictivo."""
    st.subheader("Diagnóstico predictivo")

    mensaje = (
        f"**{diagnostico.estado.etiqueta}** · "
        f"Probabilidad: {diagnostico.probabilidad:.1%}"
    )

    alertas = {
        Estado.NORMAL: st.success,
        Estado.PREVENTIVO: st.warning,
        Estado.CRITICO: st.error,
    }

    alertas[diagnostico.estado](mensaje)

    if diagnostico.estado == Estado.CRITICO:
        st.caption(
            "Prioridad urgente: solicitar evaluación inmediata del personal "
            "autorizado y aplicar el protocolo de paro seguro de la planta."
        )

    st.markdown("**Probabilidades por estado**")

    for estado in Estado:
        probabilidad = diagnostico.probabilidades[estado]

        st.progress(
            probabilidad,
            text=f"{estado.etiqueta}: {probabilidad:.1%}",
        )

    st.caption(
        "Las probabilidades del modelo no equivalen "
        "a una medición certificada del riesgo."
    )


def _obtener_api_key() -> str:
    """Recupera la credencial de Groq sin exponer su contenido."""
    try:
        clave = st.secrets[NOMBRE_SECRETO_GROQ]
    except (KeyError, FileNotFoundError):
        return ""

    return clave.strip() if isinstance(clave, str) else ""


def mostrar_documento(lecturas: Lecturas, diagnostico: Diagnostico) -> None:
    """Genera el documento técnico y navega a la pantalla de resultados."""
    st.subheader("Asistente de mantenimiento · Groq")
    st.caption(
        "Genera automáticamente un dictamen o una orden "
        "según el diagnóstico actual."
    )

    # Invalida los documentos anteriores cuando cambia la evaluación.
    contexto = (
        lecturas,
        diagnostico.estado,
        tuple(diagnostico.probabilidades.items()),
    )

    if st.session_state.get("contexto_documento") != contexto:
        st.session_state["contexto_documento"] = contexto
        st.session_state.pop("documento_ia", None)
        st.session_state.pop("error_ia", None)

    etiqueta = (
        "Generar dictamen"
        if diagnostico.estado == Estado.NORMAL
        else "Generar orden de trabajo"
    )

    if st.button(
        etiqueta,
        key="generar_documento",
        type="primary",
        width="content",
    ):
        st.session_state.pop("documento_ia", None)
        st.session_state.pop("error_ia", None)

        try:
            with st.spinner("Generando documento técnico..."):
                documento = generar_documento(
                    _obtener_api_key(),
                    lecturas,
                    diagnostico,
                )

        except ErrorGroq as error:
            st.session_state["error_ia"] = str(error)

        except Exception:
            st.session_state["error_ia"] = (
                "No se pudo generar el documento. Revisa la configuración de Groq."
            )

        else:
            # Conserva el documento y navega únicamente si la generación fue exitosa.
            st.session_state["documento_ia"] = documento
            st.switch_page("vistas/resultado.py")

    # Los errores de Groq permanecen visibles en la pantalla principal.
    if error := st.session_state.get("error_ia"):
        st.warning(
            f"{error} El diagnóstico de Machine Learning sigue disponible."
        )