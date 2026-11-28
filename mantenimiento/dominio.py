"""Contratos de datos compartidos por el entrenamiento, la inferencia y la interfaz."""

from dataclasses import dataclass
from enum import IntEnum
from math import isfinite


VARIABLES = (
    "temperatura_c",
    "vibracion_mms",
    "horas_operacion",
    "presion_psi",
)
OBJETIVO = "estado"


class Estado(IntEnum):
    """Clases objetivo definidas en el dataset del laboratorio."""

    NORMAL = 0
    PREVENTIVO = 1
    CRITICO = 2

    @property
    def etiqueta(self) -> str:
        return {
            Estado.NORMAL: "Operación normal",
            Estado.PREVENTIVO: "Mantenimiento preventivo",
            Estado.CRITICO: "Fallo crítico",
        }[self]


@dataclass(frozen=True)
class Lecturas:
    """Mediciones de la maquinaria en las unidades del dataset."""

    temperatura_c: float
    vibracion_mms: float
    horas_operacion: int
    presion_psi: float

    def __post_init__(self) -> None:
        valores = self.como_fila()
        if not all(isfinite(valor) for valor in valores.values()):
            raise ValueError("Las lecturas deben ser números finitos.")
        if any(valor < 0 for valor in valores.values()):
            raise ValueError("Las lecturas del laboratorio no admiten valores negativos.")
        if not float(self.horas_operacion).is_integer():
            raise ValueError("Las horas de operación deben ser enteras.")

    def como_fila(self) -> dict[str, float | int]:
        """Conserva el orden y los nombres de las variables de entrenamiento."""
        return {
            "temperatura_c": self.temperatura_c,
            "vibracion_mms": self.vibracion_mms,
            "horas_operacion": self.horas_operacion,
            "presion_psi": self.presion_psi,
        }


@dataclass(frozen=True)
class Diagnostico:
    """Predicción y probabilidades asociadas a las tres clases del modelo."""

    estado: Estado
    probabilidades: dict[Estado, float]

    @property
    def probabilidad(self) -> float:
        """Probabilidad estimada para la clase predicha; no es certeza física."""
        return self.probabilidades[self.estado]
