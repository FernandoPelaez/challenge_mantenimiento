"""Pantalla de visualización de documentos técnicos generados por Groq."""

import streamlit as st


def mostrar_resultado() -> None:
    """Presenta el documento técnico almacenado en la sesión."""

    if st.button(
        "Volver al inicio",
        key="volver_inicio",
        type="secondary",
        width="content",
    ):
        st.switch_page("vistas/inicio.py")

    st.title("Resultado del análisis")

    # Recupera el documento generado durante la evaluación.
    documento = st.session_state.get("documento_ia")

    if documento is None:
        st.info(
            "No hay ningún documento disponible. "
            "Regresa al inicio para realizar una evaluación."
        )
        return

    # Presenta el documento utilizando los estilos responsive existentes.
    with st.container(key="resultado_documento"):
        st.markdown(documento.contenido)

        st.divider()

        st.caption(
            f"Modelo de Groq: {documento.modelo}. "
            "Documento orientativo; requiere validación técnica."
        )


if __name__ == "__main__":
    mostrar_resultado()