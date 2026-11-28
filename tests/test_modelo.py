"""Pruebas del dataset, entrenamiento e inferencia exigidos por el challenge."""

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from entrenar import ACCURACY_MINIMO, RUTA_DATASET, cargar_dataset, entrenar
from mantenimiento.dominio import Estado, Lecturas
from mantenimiento.modelo import RUTA_MODELO, cargar_modelo, predecir


CASOS = (
    ("Operación estable", Lecturas(60, 1.5, 300, 92), Estado.NORMAL),
    ("Desgaste preventivo", Lecturas(80, 4.5, 2000, 116), Estado.PREVENTIVO),
    ("Sobrecarga crítica", Lecturas(98, 8.8, 4000, 146), Estado.CRITICO),
)


class TestModelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.modelo = cargar_modelo()

    def test_dataset_balanceado(self) -> None:
        datos = cargar_dataset(RUTA_DATASET)
        self.assertEqual(len(datos), 30)
        self.assertEqual(datos["estado"].value_counts().to_dict(), {0: 10, 1: 10, 2: 10})

    def test_limpieza_de_nulos(self) -> None:
        datos = pd.read_csv(RUTA_DATASET)
        datos.loc[len(datos)] = [None, 1.0, 100, 90.0, 0]
        with tempfile.TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "datos.csv"
            datos.to_csv(ruta, index=False)
            self.assertEqual(len(cargar_dataset(ruta)), 30)

    def test_entrenamiento_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "modelo.pkl"
            precision = entrenar(RUTA_DATASET, ruta)
            self.assertGreaterEqual(precision, ACCURACY_MINIMO)
            self.assertTrue(ruta.is_file())
            cargar_modelo(ruta)

    def test_tres_escenarios_de_estres(self) -> None:
        for nombre, lecturas, esperado in CASOS:
            with self.subTest(nombre=nombre):
                diagnostico = predecir(self.modelo, lecturas)
                self.assertEqual(diagnostico.estado, esperado)
                self.assertGreaterEqual(diagnostico.probabilidad, 0.80)
                self.assertAlmostEqual(sum(diagnostico.probabilidades.values()), 1.0)
                self.assertEqual(set(diagnostico.probabilidades), set(Estado))

    def test_inferencia_sin_dataset(self) -> None:
        # El entorno de ejecución contiene solo el modelo, nunca el CSV.
        with tempfile.TemporaryDirectory() as directorio:
            carpeta = Path(directorio)
            ruta = carpeta / RUTA_MODELO.name
            shutil.copy2(RUTA_MODELO, ruta)
            self.assertFalse((carpeta / RUTA_DATASET.name).exists())
            modelo = cargar_modelo(ruta)
            for nombre, lecturas, esperado in CASOS:
                with self.subTest(nombre=nombre):
                    self.assertEqual(predecir(modelo, lecturas).estado, esperado)

    def test_lecturas_invalidas(self) -> None:
        for valores in ((float("nan"), 1, 100, 90), (60, -1, 100, 90), (60, 1, 1.5, 90)):
            with self.subTest(valores=valores), self.assertRaises(ValueError):
                Lecturas(*valores)


if __name__ == "__main__":
    unittest.main()
