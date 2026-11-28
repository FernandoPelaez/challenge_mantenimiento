"""Entrena, evalúa y exporta el clasificador de mantenimiento predictivo."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from mantenimiento.dominio import Estado, OBJETIVO, VARIABLES
from mantenimiento.modelo import RUTA_MODELO


RUTA_DATASET = Path(__file__).resolve().parent / "sensores_planta.csv"
SEMILLA = 42
ACCURACY_MINIMO = 0.80


def cargar_dataset(ruta: Path) -> pd.DataFrame:
    """Limpia nulos y valida las condiciones mínimas del challenge."""
    datos = pd.read_csv(ruta)
    columnas = [*VARIABLES, OBJETIVO]
    if set(datos.columns) != set(columnas):
        raise ValueError(f"El CSV debe contener estas columnas: {columnas}.")

    datos = datos[columnas].dropna().apply(pd.to_numeric, errors="raise")
    if not np.isfinite(datos.to_numpy()).all():
        raise ValueError("El dataset contiene valores no finitos.")
    if (datos[list(VARIABLES)] < 0).any().any():
        raise ValueError("El dataset contiene lecturas negativas.")
    if (datos["horas_operacion"] % 1 != 0).any():
        raise ValueError("Las horas de operación deben ser enteras.")
    if datos.duplicated().any():
        raise ValueError("El dataset contiene registros duplicados.")

    clases = {estado.value for estado in Estado}
    frecuencias = datos[OBJETIVO].value_counts()
    if len(datos) < 30 or set(frecuencias.index) != clases or frecuencias.min() < 10:
        raise ValueError("Se requieren al menos 30 registros y 10 por cada estado.")

    datos[OBJETIVO] = datos[OBJETIVO].astype(int)
    return datos


def entrenar(
    ruta_dataset: Path = RUTA_DATASET,
    ruta_modelo: Path = RUTA_MODELO,
) -> float:
    """Evalúa sobre datos reservados y exporta el modelo solo si cumple la meta."""
    datos = cargar_dataset(ruta_dataset)
    X = datos[list(VARIABLES)]
    y = datos[OBJETIVO]

    # La estratificación conserva representación de las tres clases en ambos conjuntos.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEMILLA, stratify=y
    )
    modelo = RandomForestClassifier(n_estimators=100, random_state=SEMILLA)
    modelo.fit(X_train, y_train)

    precision = float(accuracy_score(y_test, modelo.predict(X_test)))
    print(f"Registros válidos: {len(datos)}")
    print(f"Distribución por estado: {y.value_counts().sort_index().to_dict()}")
    print(f"Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}")
    print(f"Precisión del modelo (Accuracy): {precision * 100:.2f}%")

    if precision < ACCURACY_MINIMO:
        raise RuntimeError("Accuracy inferior al 80 %. No se exportó un nuevo modelo.")

    # Se exporta exactamente el modelo evaluado; el conjunto de prueba no se reutiliza.
    joblib.dump(modelo, ruta_modelo, compress=3)
    print(f"Modelo exportado: {ruta_modelo.name}")
    return precision


if __name__ == "__main__":
    entrenar()
