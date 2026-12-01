# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: tests/test_inference.py)
# Qué hace: Pruebas de consistencia entre evaluación congelada e inferencia cruda.
# Clave para el profesor:
#   - Recalcula el umbral desde validation_predictions.csv y verifica selection.json.
#   - Corre infer() desde los FITS originales en los ejemplos más cercanos al
#     umbral de cada clase y valida coincidencia de predicción y score (< 0.002).
# ==============================================================================

import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from ztf.evaluate import choose_threshold
from ztf.infer import infer

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'experimentos/vit_base_seed42'


class InferenceTests(unittest.TestCase):
    def test_threshold_reproduced_from_validation_only(self):
        predictions = pd.read_csv(RUN/'evaluacion/validation_predictions.csv')
        threshold, _ = choose_threshold(predictions.label, predictions.score)
        selected = json.loads((RUN/'selection.json').read_text())
        self.assertAlmostEqual(threshold, selected['threshold'], places=6)

    def test_raw_fits_predictions_match_frozen_evaluation(self):
        predictions = pd.read_csv(RUN/'evaluacion/test_predictions.csv')
        threshold = json.loads((RUN/'selection.json').read_text())['threshold']
        # Comprobar ejemplos próximos al umbral de cada clase, no solo aciertos fáciles.
        predictions['distance'] = abs(predictions.score-threshold)
        examples = predictions.sort_values('distance').groupby('label').head(1)
        temp_root = ROOT/'tmp'
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            destination = Path(directory).resolve()
            self.assertTrue(destination.is_relative_to(temp_root.resolve()))
            for record in examples.itertuples():
                result = infer(RUN, destination/f'{record.sample_id}.png', ROOT/record.source, int(record.row))
                self.assertEqual(result['prediction'], record.prediction)
                self.assertLess(abs(result['score']-record.score), .002)


if __name__ == '__main__':
    unittest.main(verbosity=2)
