# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: ztf/data.py)
# Qué hace: Define la normalización idéntica para preparación e inferencia, el
#           Dataset de PyTorch (Triplets) y el aumento de datos (augment_batch).
# Clave para el profesor:
#   - Canales en orden ['science', 'reference', 'difference'], forma (3, 63, 63).
#   - preprocess() normaliza cada muestra y canal con mediana y 1.4826*MAD
#     (std como respaldo si MAD<=1e-6), pero fija center=0 en 'difference' para
#     conservar su cero y signo físicos. Luego aplica asinh(clip(z, -100, 100)).
#   - augment_batch() hace flips H/V con p=0.5 compartidos por los 3 canales.
# ==============================================================================

"""El mismo preprocesamiento se utiliza al preparar datos e inferir."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

PREPROCESS = {'version': 1, 'channels': ['science', 'reference', 'difference'],
              'shape': [3, 63, 63], 'clip_sigma': 100.0,
              'description': 'mediana/MAD por canal; difference conserva cero; asinh(clip(z,-100,100))'}


def preprocess(images):
    x = np.array(images, dtype=np.float32, copy=True)
    single = x.ndim == 3
    if single:
        x = x[None]
    if x.ndim != 4 or x.shape[1:] != (3, 63, 63):
        raise ValueError(f'Forma esperada (N,3,63,63) o (3,63,63); recibida {x.shape}')
    flat = x.reshape(len(x), 3, -1)
    finite = np.isfinite(flat)
    if (finite.sum(-1) == 0).any():
        raise ValueError('Canal sin píxeles válidos; no es posible inferir')
    valid = np.where(finite, flat, np.nan)
    median = np.nanmedian(valid, axis=-1, keepdims=True)
    mad = 1.4826 * np.nanmedian(np.abs(valid - median), axis=-1, keepdims=True)
    std = np.nanstd(valid, axis=-1, keepdims=True)
    scale = np.where(mad > 1e-6, mad, np.maximum(std, 1e-6))
    center = median.copy()
    center[:, 2] = 0  # Conserva el signo físico de difference.
    flat = np.where(finite, flat, center)
    z = (flat - center) / scale
    result = np.arcsinh(np.clip(z, -100, 100)).reshape(x.shape)
    return result[0] if single else result


class Triplets(Dataset):
    def __init__(self, root, manifest, split):
        self.root = Path(root)
        self.records = manifest.loc[manifest['split'] == split].reset_index(drop=True)
        self.ids = self.records['sample_id'].to_numpy(dtype=np.int64)
        self.labels = self.records['label'].to_numpy(dtype=np.float32)
        self.images = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self.images is None:
            self.images = np.load(self.root/'datos_preparados/images.npy', mmap_mode='r')
        sample_id = int(self.ids[index])
        x = np.array(self.images[sample_id], dtype=np.float32)
        return torch.from_numpy(x), torch.tensor(self.labels[index]), sample_id


def augment_batch(x):
    # Una decisión por ejemplo, compartida por los tres canales.
    horizontal = torch.rand(len(x), device=x.device) < .5
    vertical = torch.rand(len(x), device=x.device) < .5
    x = torch.where(horizontal[:, None, None, None], x.flip(-1), x)
    return torch.where(vertical[:, None, None, None], x.flip(-2), x)
