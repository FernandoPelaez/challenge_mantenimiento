"""Pruebas automatizadas de los componentes de interfaz."""

import unittest
from pathlib import Path
from unittest.mock import patch

from mantenimiento.groq_service import DocumentoIA, ErrorGroq

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


RUTA_PROYECTO = Path(__file__).resolve().parents[1]
RUTA_INICIO = RUTA_PROYECTO / "vistas" / "inicio.py"


@unittest.skipIf(AppTest is None, "Streamlit no está instalado")
class TestInterfaz(unittest.TestCase):
    """Verifica la presentación, generación y gestión de documentos."""

    def crear_app(self):
        """Inicializa la pantalla de inicio con credenciales simuladas."""
        app = AppTest.from_file(
            str(RUTA_INICIO),
            default_timeout=15,
        )

        app.secrets["GROQ_API_KEY"] = "clave-simulada-para-pruebas"
        app.run()

        self.assertFalse(app.exception)

        return app

    def test_alertas_y_metricas_de_tres_estados(self) -> None:
        """Comprueba las métricas y alertas de los tres estados operativos."""
        app = self.crear_app()

        escenarios = (
            ((60.0, 1.5, 300, 92.0), "success"),
            ((80.0, 4.5, 2000, 116.0), "warning"),
            ((98.0, 8.8, 4000, 146.0), "error"),
        )

        for valores, alerta in escenarios:
            with self.subTest(alerta=alerta):
                for indice, valor in enumerate(valores):
                    app.sidebar.slider[indice].set_value(valor)

                app.run()

                self.assertFalse(app.exception)
                self.assertEqual(len(app.metric), 4)
                self.assertEqual(len(getattr(app, alerta)), 1)

    def test_resiliencia_ante_fallo_de_groq(self) -> None:
        """Verifica que un fallo de Groq no interrumpa el diagnóstico."""
        app = self.crear_app()

        with patch(
            "mantenimiento.interfaz.generar_documento",
            side_effect=ErrorGroq("API no disponible"),
        ):
            app.button(key="generar_documento").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.success), 1)

        self.assertTrue(
            any(
                "Machine Learning sigue disponible" in aviso.value
                for aviso in app.warning
            )
        )

    def test_no_reutiliza_documento_de_otra_lectura(self) -> None:
        """Comprueba la navegación y la invalidación de documentos anteriores."""
        app = self.crear_app()

        documento = DocumentoIA(
            "DICTAMEN DE PRUEBA",
            "modelo-simulado",
        )

        # Simula la navegación para mantener aislada la pantalla bajo prueba.
        with (
            patch(
                "mantenimiento.interfaz.generar_documento",
                return_value=documento,
            ),
            patch(
                "mantenimiento.interfaz.st.switch_page",
            ) as navegar,
        ):
            app.button(key="generar_documento").click().run()

        self.assertFalse(app.exception)

        # Verifica el almacenamiento del documento y su destino de navegación.
        self.assertEqual(
            app.session_state["documento_ia"],
            documento,
        )

        navegar.assert_called_once_with("vistas/resultado.py")

        # Una modificación de los sensores debe invalidar el documento anterior.
        app.sidebar.slider(key="_temperatura").set_value(80.0).run()

        self.assertFalse(app.exception)
        self.assertNotIn("documento_ia", app.session_state)

        self.assertEqual(
            app.session_state["lecturas_sensores"].temperatura_c,
            80.0,
        )


if __name__ == "__main__":
    unittest.main()