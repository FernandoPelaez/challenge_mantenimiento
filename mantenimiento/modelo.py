"""Carga e inferencia del modelo, sin dependencias del archivo CSV ni de Groq."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from mantenimiento.dominio import Diagnostico, Estado, Lecturas, VARIABLES


RUTA_MODELO = Path(__file__).resolve().parents[1] / "modelo_mantenimiento.pkl"


def cargar_modelo(ruta: Path = RUTA_MODELO) -> RandomForestClassifier:
    """Carga únicamente el artefacto de entrenamiento confiable del proyecto."""
    # Joblib deserializa código ejecutable: no cargar archivos de origen desconocido.
    modelo = joblib.load(ruta)
    if not isinstance(modelo, RandomForestClassifier):
        raise ValueError("El archivo no contiene un RandomForestClassifier.")

    check_is_fitted(modelo)
    if tuple(getattr(modelo, "feature_names_in_", ())) != VARIABLES:
        raise ValueError("Las variables del modelo no coinciden con el contrato.")
    if set(modelo.classes_) != {estado.value for estado in Estado}:
        raise ValueError("El modelo debe contener las tres clases de severidad.")
    return modelo


def predecir(modelo: RandomForestClassifier, lecturas: Lecturas) -> Diagnostico:
    """Transforma las lecturas en un diagnóstico multiclase."""
    entrada = pd.DataFrame([lecturas.como_fila()], columns=list(VARIABLES))
    estado = Estado(int(modelo.predict(entrada)[0]))

    # classes_ determina el orden real de las columnas de predict_proba.
    probabilidades = {
        Estado(int(clase)): float(probabilidad)
        for clase, probabilidad in zip(
            modelo.classes_, modelo.predict_proba(entrada)[0], strict=True
        )
    }
    return Diagnostico(estado, probabilidades)
