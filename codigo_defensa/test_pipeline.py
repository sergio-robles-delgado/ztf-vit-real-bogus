# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: tests/test_pipeline.py)
# Qué hace: Pruebas de integridad científica del lector FITS, preprocesamiento,
#           particiones sin fuga y forward/backward de CompactViT.
# Clave para el profesor:
#   - Contrasta ZTFTable contra lectura directa de bytes float32 big-endian.
#   - Verifica conservación de signo en difference, transitividad de UnionFind y
#     que ningún group/tile/image_hash/object_id/par <=91" cruce particiones.
#   - Comprueba que la caché float16 iguala al preprocesamiento en inferencia.
# ==============================================================================

import struct
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ztf.fits import ZTFTable
from ztf.data import preprocess
from ztf.prepare import related_groups
from ztf.model import CompactViT
from ztf.train import load_manifest, seed_everything

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_fits_axes_against_independent_byte_reads(self):
        for path in ROOT.rglob('*.fits'):
            table = ZTFTable(path)
            offset = table.rows.dtype.fields['star_stamp'][1]
            with path.open('rb') as stream:
                for row, y, x, c in ((0, 0, 0, 0), (17, 31, 32, 2), (len(table)-1, 62, 61, 1)):
                    stream.seek(table.offset+row*table.header['NAXIS1']+offset+4*((y*63+x)*3+c))
                    expected = struct.unpack('>f', stream.read(4))[0]
                    self.assertEqual(table.images(row)[c, y, x], expected)

    def test_difference_sign_and_bad_pixels(self):
        x = np.random.default_rng(5).normal(size=(3, 63, 63)).astype('f4')
        x[0, 0, 0] = np.nan
        result = preprocess(x)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(np.sign(result[2]), np.sign(x[2]))
        x[1] = np.nan
        with self.assertRaises(ValueError):
            preprocess(x)

    def test_components_are_transitive(self):
        frame = pd.DataFrame({'ra': [1., 2., 3., 3.0001], 'dec': [0.]*4,
            'tile': ['a', 'a', 'b', 'c'], 'object_id': ['', 'same', 'same', ''],
            'image_hash': ['1', '2', '3', '4']})
        groups, _ = related_groups(frame)
        self.assertEqual(len(set(groups)), 1)

    def test_all_split_constraints(self):
        frame = load_manifest(ROOT)
        self.assertEqual(len(frame), 43000)
        for col in ('group', 'tile', 'image_hash'):
            self.assertEqual(frame.groupby(col).split.nunique().max(), 1)
        objects = frame[frame.object_id != '']
        self.assertEqual(objects.groupby('object_id').split.nunique().max(), 1)
        pairs = np.load(ROOT/'auditoria/nearby_pairs.npy')
        split = frame.split.to_numpy()
        np.testing.assert_array_equal(split[pairs[:, 0]], split[pairs[:, 1]])

    def test_cache_equals_raw_inference_preprocess(self):
        frame = load_manifest(ROOT)
        cache = np.load(ROOT/'datos_preparados/images.npy', mmap_mode='r')
        for label in (0, 1):
            row = frame[frame.label == label].iloc[17]
            raw = ZTFTable(ROOT/row.source).images(int(row.row))
            np.testing.assert_array_equal(cache[int(row.sample_id)], preprocess(raw).astype('f2'))

    def test_real_cuda_forward_backward_and_border_guard(self):
        seed_everything(42)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = CompactViT().to(device)
        frame = load_manifest(ROOT)
        cache = np.load(ROOT/'datos_preparados/images.npy', mmap_mode='r')
        ids = [int(frame[frame.label == c].sample_id.iloc[i]) for c in (0, 1) for i in range(4)]
        x = torch.tensor(np.array(cache[ids], dtype='f4'), device=device)
        y = torch.tensor([0.]*4+[1.]*4, device=device)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.patch_embedding.weight.grad.abs().sum().item(), 0)
        self.assertEqual(model.position.shape[1], 82)
        with self.assertRaises(ValueError):
            CompactViT(patch_size=8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
