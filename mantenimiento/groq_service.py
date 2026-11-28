"""Integración con Groq: selección de modelo y generación de documentos técnicos."""

import re
from dataclasses import dataclass
from uuid import uuid4

from mantenimiento.dominio import Diagnostico, Estado, Lecturas


SYSTEM_PROMPT = (
    "Eres un Jefe de Mantenimiento Industrial. Redacta en español, con lenguaje "
    "técnico, conciso y profesional. Utiliza únicamente las lecturas y el diagnóstico "
    "proporcionados; no inventes umbrales, causas confirmadas, normas o datos de la "
    "máquina. Las indicaciones son propuestas académicas sujetas a validación por "
    "personal autorizado y a los procedimientos de la planta. Nunca recomiendes "
    "intervenir maquinaria energizada ni omitir controles de seguridad. No utilices "
    "herramientas externas. Devuelve exclusivamente el contenido solicitado en Markdown."
)
MODELOS_PREFERIDOS = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
)
MODELOS_EXCLUIDOS = (
    "whisper", "guard", "tts", "playai", "embed", "orpheus", "audio", "speech",
    "compound", "moderation", "transcri", "rerank", "vision", "image",
)


class ErrorGroq(RuntimeError):
    """Error controlado que permite conservar el diagnóstico de Machine Learning."""


@dataclass(frozen=True)
class DocumentoIA:
    """Documento generado y modelo que atendió la solicitud."""

    contenido: str
    modelo: str


def seleccionar_modelos(client) -> list[str]:
    """Consulta los modelos activos y prioriza los destinados a chat de texto."""
    modelos = {
        modelo.id
        for modelo in client.models.list().data
        if getattr(modelo, "active", True) is not False
        and not any(fragmento in modelo.id.lower() for fragmento in MODELOS_EXCLUIDOS)
    }
    preferidos = [modelo for modelo in MODELOS_PREFERIDOS if modelo in modelos]
    restantes = sorted(modelos - set(preferidos), key=lambda m: ("llama" not in m.lower(), m))
    candidatos = preferidos + restantes
    if not candidatos:
        raise ErrorGroq("No hay modelos de chat activos disponibles en Groq.")
    return candidatos


def construir_mensajes(lecturas: Lecturas, diagnostico: Diagnostico) -> list[dict[str, str]]:
    """Adapta las instrucciones de generación al estado detectado por Random Forest."""
    contexto = (
        f"Temperatura: {lecturas.temperatura_c:.1f} °C\n"
        f"Vibración: {lecturas.vibracion_mms:.1f} mm/s\n"
        f"Horas de operación: {lecturas.horas_operacion}\n"
        f"Presión: {lecturas.presion_psi:.1f} PSI\n"
        f"Estado ML: {diagnostico.estado.value} - {diagnostico.estado.etiqueta}\n"
        f"Probabilidad estimada de la clase: {diagnostico.probabilidad:.1%}\n\n"
    )
    if diagnostico.estado == Estado.NORMAL:
        instruccion = (
            "Escribe un dictamen de monitoreo preventivo de dos o tres oraciones. "
            "Indica seguimiento de las lecturas y revisión de rutina. No generes una "
            "orden de trabajo ni encabezados adicionales."
        )
    else:
        prioridad = (
            "Prioridad urgente. Incluye el protocolo de paro seguro según el procedimiento "
            "de la planta, notificación a responsables y aislamiento de energías por "
            "personal autorizado antes de intervenir. No indiques parámetros de reparación."
            if diagnostico.estado == Estado.CRITICO
            else "Prioridad preventiva. Propón una revisión programada por personal autorizado."
        )
        instruccion = (
            f"{prioridad}\n"
            "Genera una orden de trabajo en Markdown con estos tres encabezados exactos, "
            "en este orden y sin encabezados adicionales:\n"
            "### Diagnóstico\nResumen del estado y las lecturas, sin inventar causas.\n"
            "### Acciones técnicas\nExactamente tres acciones numeradas del 1 al 3.\n"
            "### Equipo de seguridad (EPP)\nEPP orientativo según la evaluación de riesgos "
            "y el procedimiento autorizado de la planta.\n"
            "No incluyas folio: el sistema lo asignará automáticamente."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": contexto + instruccion},
    ]


def formatear_documento(texto: str, estado: Estado) -> str:
    """Asigna el folio local y comprueba la estructura mínima de la orden."""
    if not texto.strip():
        raise ErrorGroq("Groq devolvió una respuesta vacía. Intenta nuevamente.")
    if estado == Estado.NORMAL:
        return f"### Dictamen de monitoreo preventivo\n\n{texto.strip()}"

    patron = (
        r"(?im)^###\s+Diagnóstico\s*\n(?P<diagnostico>.+?)"
        r"^###\s+Acciones técnicas\s*\n(?P<acciones>.+?)"
        r"^###\s+Equipo de seguridad \(EPP\)\s*\n(?P<epp>.+)$"
    )
    secciones = re.search(patron, texto.strip(), flags=re.DOTALL)
    campos = ("diagnostico", "acciones", "epp")
    if not secciones or not all(secciones.group(campo).strip() for campo in campos):
        raise ErrorGroq("Groq no devolvió las secciones requeridas. Intenta nuevamente.")
    numeros = re.findall(r"(?m)^\s*(\d+)[.)]\s+\S", secciones.group("acciones"))
    if numeros != ["1", "2", "3"]:
        raise ErrorGroq("La orden no contiene tres acciones numeradas. Intenta nuevamente.")

    folio = f"OT-{uuid4().hex[:12].upper()}"
    prioridad = "urgente" if estado == Estado.CRITICO else "preventiva"
    return (
        f"## Orden de trabajo {prioridad}\n\n**Folio:** {folio}\n\n"
        f"{secciones.group(0).strip()}"
    )


def _mensaje_error(error: Exception) -> str:
    """Traduce fallos de API sin exponer claves, peticiones ni respuestas internas."""
    codigo = getattr(error, "status_code", None)
    if codigo == 401:
        return "La API Key de Groq no es válida. Revisa la configuración de secrets."
    if codigo == 403:
        return "La cuenta de Groq no tiene permisos para esta operación."
    if codigo == 429:
        return "Se alcanzó el límite de peticiones de Groq. Intenta más tarde."
    return "No fue posible consultar Groq. Verifica la conexión y vuelve a intentarlo."


def generar_con_cliente(client, lecturas: Lecturas, diagnostico: Diagnostico) -> DocumentoIA:
    """Genera el documento; admite clientes simulados para pruebas sin credenciales."""
    try:
        candidatos = seleccionar_modelos(client)
        mensajes = construir_mensajes(lecturas, diagnostico)
        for modelo in candidatos:
            try:
                respuesta = client.chat.completions.create(
                    model=modelo, messages=mensajes, max_completion_tokens=1800
                )
            except Exception as error:
                # Si un modelo dejó de existir después del listado, prueba el siguiente.
                if getattr(error, "status_code", None) == 404 or getattr(error, "code", None) in (
                    "model_not_found", "model_decommissioned", "model_not_supported",
                ):
                    continue
                raise
            texto = (respuesta.choices[0].message.content or "") if respuesta.choices else ""
            return DocumentoIA(formatear_documento(texto, diagnostico.estado), modelo)
        raise ErrorGroq("Los modelos de chat seleccionados ya no están disponibles.")
    except ErrorGroq:
        raise
    except Exception as error:
        raise ErrorGroq(_mensaje_error(error)) from error


def generar_documento(api_key: str, lecturas: Lecturas, diagnostico: Diagnostico) -> DocumentoIA:
    """Crea un cliente de vida corta, con tiempo de espera y reintentos acotados."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ErrorGroq("Configura GROQ_API_KEY antes de generar el documento.")
    try:
        from groq import Groq

        with Groq(api_key=api_key.strip(), timeout=20.0, max_retries=0) as client:
            return generar_con_cliente(client, lecturas, diagnostico)
    except ErrorGroq:
        raise
    except Exception as error:
        raise ErrorGroq(_mensaje_error(error)) from error
