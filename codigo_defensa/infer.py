# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: ztf/infer.py)
# Qué hace: Ejecuta inferencia sobre un candidato individual desde FITS (--fits y
#           --row) o arreglo NPY (--npy) generando figura PNG y JSON.
# Clave para el profesor:
#   - Carga best.pt y selection.json (umbral congelado de validación).
#   - Aplica preprocess(raw).astype(np.float16).astype(np.float32) para replicar
#     exactamente la cuantización de la caché usada en entrenamiento.
#   - Advierte que sigmoid(logit) es una puntuación visual no calibrada.
# ==============================================================================

"""Inferencia de un candidato recortado: FITS tabular por fila o triplete NPY crudo."""
import json
from pathlib import Path
import numpy as np
import torch
from .fits import ZTFTable
from .data import preprocess
from .evaluate import load_model
from .prepare import plot_triplets


def infer(run, destination, fits_path=None, row=None, npy_path=None):
    run, destination = Path(run), Path(destination)
    if destination.exists() or destination.with_suffix('.json').exists():
        raise FileExistsError('La salida ya existe; elija otro nombre')
    if bool(fits_path) == bool(npy_path):
        raise ValueError('Elija un FITS tabular o un NPY, exclusivamente')
    if fits_path:
        table = ZTFTable(fits_path)
        if row is None or not 0 <= row < len(table):
            raise ValueError('Debe indicar --row válido, numerado desde cero')
        raw = table.images(row)
    else:
        raw = np.load(npy_path, allow_pickle=False)
        if raw.shape == (63, 63, 3):
            raw = np.moveaxis(raw, -1, 0)
        if raw.shape != (3, 63, 63):
            raise ValueError('El NPY debe ser CHW=(3,63,63) o HWC=(63,63,3), science/reference/difference')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_model(run/'best.pt', device)
    selection = json.loads((run/'selection.json').read_text())
    # La caché de entrenamiento es float16; reproducir también esa cuantización.
    image = preprocess(raw).astype(np.float16).astype(np.float32)
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, enabled=checkpoint['config']['training']['amp'] and device.type == 'cuda'):
            logits = model(torch.from_numpy(image[None]).to(device))
        score = float(torch.sigmoid(logits.float()).item())
    prediction = int(score >= selection['threshold'])
    result = {'score': score, 'threshold': selection['threshold'], 'prediction': prediction,
              'label': 'candidato real del conjunto' if prediction else 'detección espuria (bogus)',
              'input': str(fits_path or npy_path), 'row': row,
              'scope': 'Puntuación visual no calibrada; no confirma una supernova.'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    plot_triplets([image], [prediction], destination,
                  [f'Pred={prediction}\ns={score:.3f}\numbral={selection["threshold"]:.3f}'])
    destination.with_suffix('.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result
