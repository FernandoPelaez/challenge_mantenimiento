"""Pruebas de la integración con Groq mediante un cliente simulado, sin red."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from mantenimiento.dominio import Diagnostico, Estado, Lecturas
from mantenimiento.groq_service import (
    ErrorGroq,
    construir_mensajes,
    formatear_documento,
    generar_con_cliente,
    generar_documento,
    seleccionar_modelos,
)


ORDEN_EJEMPLO = (
    "### Diagnóstico\nRevisión de las lecturas detectadas.\n\n"
    "### Acciones técnicas\n"
    "1. Notificar al responsable.\n"
    "2. Aplicar el procedimiento autorizado de la planta.\n"
    "3. Registrar los hallazgos de la revisión.\n\n"
    "### Equipo de seguridad (EPP)\nSegún la evaluación de riesgos."
)


def respuesta_simulada(texto: str) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=texto))])


def cliente_simulado(*modelos: str) -> Mock:
    cliente = Mock()
    cliente.models.list.return_value = SimpleNamespace(
        data=[SimpleNamespace(id=modelo, active=True) for modelo in modelos]
    )
    cliente.chat.completions.create.return_value = respuesta_simulada(ORDEN_EJEMPLO)
    return cliente


class ErrorAPISimulado(Exception):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__("Información interna que no debe mostrarse al usuario")


class TestGroq(unittest.TestCase):
    def setUp(self) -> None:
        self.lecturas = Lecturas(98, 8.8, 4000, 146)
        self.diagnostico = Diagnostico(
            Estado.CRITICO, {Estado.NORMAL: 0.0, Estado.PREVENTIVO: 0.03, Estado.CRITICO: 0.97}
        )

    def test_seleccion_dinamica(self) -> None:
        cliente = cliente_simulado("whisper-large-v3", "openai/gpt-oss-20b", "llama-3.1-8b-instant")
        self.assertEqual(seleccionar_modelos(cliente), ["llama-3.1-8b-instant", "openai/gpt-oss-20b"])
        cliente.models.list.assert_called_once()

    def test_orden_critica(self) -> None:
        cliente = cliente_simulado("llama-3.1-8b-instant")
        documento = generar_con_cliente(cliente, self.lecturas, self.diagnostico)
        self.assertIn("Orden de trabajo urgente", documento.contenido)
        self.assertRegex(documento.contenido, r"OT-[A-F0-9]{12}")
        self.assertIn("### Equipo de seguridad (EPP)", documento.contenido)
        mensajes = cliente.chat.completions.create.call_args.kwargs["messages"]
        self.assertIn("Jefe de Mantenimiento Industrial", mensajes[0]["content"])
        self.assertIn("paro seguro", mensajes[1]["content"])
        self.assertIn("98.0 °C", mensajes[1]["content"])

    def test_orden_preventiva(self) -> None:
        diagnostico = Diagnostico(
            Estado.PREVENTIVO, {Estado.NORMAL: 0.0, Estado.PREVENTIVO: 1.0, Estado.CRITICO: 0.0}
        )
        cliente = cliente_simulado("openai/gpt-oss-20b")
        documento = generar_con_cliente(cliente, self.lecturas, diagnostico)
        self.assertIn("Orden de trabajo preventiva", documento.contenido)
        self.assertIn("revisión programada", construir_mensajes(self.lecturas, diagnostico)[1]["content"])

    def test_dictamen_normal(self) -> None:
        diagnostico = Diagnostico(
            Estado.NORMAL, {Estado.NORMAL: 1.0, Estado.PREVENTIVO: 0.0, Estado.CRITICO: 0.0}
        )
        cliente = cliente_simulado("llama-3.1-8b-instant")
        cliente.chat.completions.create.return_value = respuesta_simulada("Continuar monitoreo de rutina.")
        documento = generar_con_cliente(cliente, Lecturas(60, 1.5, 300, 92), diagnostico)
        self.assertIn("Dictamen de monitoreo preventivo", documento.contenido)
        self.assertNotIn("Folio", documento.contenido)

    def test_respaldo_si_modelo_desaparece(self) -> None:
        cliente = cliente_simulado("llama-3.1-8b-instant", "openai/gpt-oss-20b")
        cliente.chat.completions.create.side_effect = [ErrorAPISimulado(404), respuesta_simulada(ORDEN_EJEMPLO)]
        documento = generar_con_cliente(cliente, self.lecturas, self.diagnostico)
        self.assertEqual(documento.modelo, "openai/gpt-oss-20b")
        self.assertEqual(cliente.chat.completions.create.call_count, 2)

    def test_errores_de_autenticacion_y_limite(self) -> None:
        for codigo, mensaje in ((401, "API Key"), (429, "límite de peticiones")):
            with self.subTest(codigo=codigo):
                cliente = cliente_simulado("llama-3.1-8b-instant")
                cliente.chat.completions.create.side_effect = ErrorAPISimulado(codigo)
                with self.assertRaisesRegex(ErrorGroq, mensaje) as error:
                    generar_con_cliente(cliente, self.lecturas, self.diagnostico)
                self.assertNotIn("Información interna", str(error.exception))
                self.assertEqual(cliente.chat.completions.create.call_count, 1)
                self.assertEqual(self.diagnostico.estado, Estado.CRITICO)

    def test_error_al_listar_modelos(self) -> None:
        cliente = cliente_simulado("llama-3.1-8b-instant")
        cliente.models.list.side_effect = ErrorAPISimulado(401)
        with self.assertRaisesRegex(ErrorGroq, "API Key"):
            generar_con_cliente(cliente, self.lecturas, self.diagnostico)
        cliente.chat.completions.create.assert_not_called()

    def test_sin_modelos_de_chat(self) -> None:
        cliente = cliente_simulado("whisper-large-v3", "llama-guard")
        with self.assertRaisesRegex(ErrorGroq, "No hay modelos"):
            seleccionar_modelos(cliente)

    def test_clave_ausente(self) -> None:
        with self.assertRaisesRegex(ErrorGroq, "GROQ_API_KEY"):
            generar_documento("", self.lecturas, self.diagnostico)

    def test_respuesta_incompleta(self) -> None:
        for texto in ("", "Sin secciones", ORDEN_EJEMPLO.replace("3. Registrar", "4. Registrar")):
            with self.subTest(texto=texto), self.assertRaises(ErrorGroq):
                formatear_documento(texto, Estado.CRITICO)


if __name__ == "__main__":
    unittest.main()
