"""Punto de entrada, configuración y navegación de la aplicación."""

from pathlib import Path

import streamlit as st


# Ruta absoluta de la hoja de estilos.
RUTA_ESTILOS = Path(__file__).resolve().parent / "assets" / "estilos.css"


def cargar_estilos() -> None:
    """Aplica los estilos personalizados a todas las pantallas."""
    if RUTA_ESTILOS.is_file():
        st.html(RUTA_ESTILOS)


def main() -> None:
    """Configura la aplicación y gestiona la navegación entre pantallas."""
    st.set_page_config(
        page_title="Mantenimiento predictivo",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="auto",
    )

    cargar_estilos()

    # Registra las pantallas disponibles en la aplicación.
    inicio = st.Page(
        "vistas/inicio.py",
        title="Inicio",
        default=True,
    )

    resultado = st.Page(
        "vistas/resultado.py",
        title="Resultado del análisis",
        url_path="resultado",
    )

    # La navegación se realiza mediante los botones de cada pantalla.
    navegacion = st.navigation(
        [inicio, resultado],
        position="hidden",
    )

    navegacion.run()


if __name__ == "__main__":
    main()