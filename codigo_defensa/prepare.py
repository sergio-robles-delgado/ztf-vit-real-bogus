# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: ztf/prepare.py)
# Qué hace: Audita los 43,000 registros crudos, agrupa muestras relacionadas para
#           evitar fuga entre particiones, divide train/val/test y genera la caché.
# Clave para el profesor:
#   - related_groups() usa UnionFind + cKDTree esférico para unir en una misma
#     componente conexa registros con igual tile (campo+CCD+cuadrante),
#     object_id, image_hash o distancia <= 91 arcsec.
#   - assign_splits() usa GroupShuffleSplit (~70/15/15) solo con tamaños y clases.
#   - Guarda datos_preparados/images.npy (float16), manifest.csv, COMPLETE (SHA-256)
#     y reportes en auditoria/.
# ==============================================================================

"""Auditoría completa y partición por componentes relacionados, antes de entrenar."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupShuffleSplit
from .fits import ZTFTable, text
from .data import preprocess, PREPROCESS


class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, a):
        while a != self.parent[a]:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def related_groups(frame, radius_arcsec=91.0):
    uf = UnionFind(len(frame))
    # Mismo tile: campo+CCD+cuadrante en cualquier época; también mismo objeto/hash.
    for column in ('tile', 'object_id', 'image_hash'):
        seen = {}
        for i, value in enumerate(frame[column]):
            if not value:
                continue
            if value in seen:
                uf.union(i, seen[value])
            else:
                seen[value] = i
    ra, dec = np.deg2rad(frame['ra'].to_numpy()), np.deg2rad(frame['dec'].to_numpy())
    xyz = np.column_stack((np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)))
    radius = 2*np.sin(np.deg2rad(radius_arcsec/3600)/2)
    pairs = cKDTree(xyz).query_pairs(radius, output_type='ndarray')
    for a, b in pairs:
        uf.union(a, b)
    return np.array([uf.find(i) for i in range(len(frame))]), pairs


def assign_splits(frame, seed=42):
    y, groups = frame['label'].to_numpy(), frame['group'].to_numpy()
    indices = np.arange(len(frame))
    target = np.array([.70, .15, .15])
    best = None
    # Solamente distribución de etiquetas/tamaños; nunca puntuaciones del modelo.
    for attempt in range(100):
        a, test = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=seed+attempt).split(indices, y, groups))
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.15/.85, random_state=seed+1000+attempt).split(a, y[a], groups[a]))
        sets = (a[tr], a[va], test)
        counts = np.array([[np.sum(y[s] == c) for c in (0, 1)] for s in sets])
        if (counts < 100).any():
            continue
        cost = float(np.square(counts / np.bincount(y)[None] - target[:, None]).sum())
        if best is None or cost < best[0]:
            best = cost, sets
    if best is None:
        raise ValueError('No se pudo formar una partición con ambas clases; revisar componentes')
    result = np.empty(len(frame), dtype=object)
    for name, ids in zip(('train', 'val', 'test'), best[1]):
        result[ids] = name
    return result


def plot_triplets(images, labels, destination, names=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(images), 3, figsize=(8, 2.25*len(images)), squeeze=False)
    for r, x in enumerate(images):
        for c, channel in enumerate(PREPROCESS['channels']):
            v = np.percentile(np.abs(x[c]), 99.5)
            axes[r, c].imshow(x[c], cmap='gray' if c < 2 else 'RdBu_r', vmin=-max(v, .01), vmax=max(v, .01), origin='lower')
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(channel)
        axes[r, 0].set_ylabel(names[r] if names else ('Real' if labels[r] else 'Bogus'))
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def prepare(root, seed=42):
    root = Path(root)
    out = root/'datos_preparados'
    if out.exists():
        raise FileExistsError('datos_preparados ya existe; se conserva. Use otro proyecto para rehacerlo.')
    sources = []
    for label, filename in ((0, 'new_bogus_zg.fits'), (1, 'new_real_zg.fits')):
        paths = list(root.rglob(filename))
        if len(paths) != 1:
            raise ValueError(f'Se necesita exactamente un {filename}; encontrados {len(paths)}')
        table = ZTFTable(paths[0])
        sources.append((label, paths[0], table))
    out.mkdir()
    (root/'auditoria').mkdir(exist_ok=True)
    total = sum(len(t) for _, _, t in sources)
    cache = np.lib.format.open_memmap(out/'images.npy', mode='w+', dtype=np.float16, shape=(total, 3, 63, 63))
    records, stats, examples, example_labels = [], [], [], []
    sample_id = 0
    pattern = re.compile(r'^(ztf_(\d+)_(\d+)_(zg)_c(\d+)_o_q(\d+))(?:_|$)')
    for label, path, table in sources:
        summary = {'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size, 'rows': len(table),
                   'label': label, 'nonfinite_pixels': 0, 'nonfinite_records': 0,
                   'constant_channels': 0, 'fully_invalid_channels': 0,
                   'negative_pixels': [0, 0, 0], 'numpy_shape': list(table.rows['star_stamp'].shape),
                   'header': table.header}
        for start in range(0, len(table), 128):
            stop = min(start+128, len(table))
            images = table.images(slice(start, stop))
            finite = np.isfinite(images)
            summary['nonfinite_pixels'] += int((~finite).sum())
            summary['nonfinite_records'] += int((~finite).any((1, 2, 3)).sum())
            summary['fully_invalid_channels'] += int((~finite.any((2, 3))).sum())
            if summary['fully_invalid_channels']:
                raise ValueError('Hay un canal completamente inválido; revisar antes de entrenar')
            clean = np.where(finite, images, np.nan)
            constant = np.nanmax(clean, axis=(2, 3)) - np.nanmin(clean, axis=(2, 3)) < 1e-6
            summary['constant_channels'] += int(constant.sum())
            summary['negative_pixels'] = (np.array(summary['negative_pixels']) + (images < 0).sum((0, 2, 3))).tolist()
            processed = preprocess(images)
            cache[sample_id:sample_id+len(images)] = processed.astype(np.float16)
            if start == 0:
                examples.extend(processed[:3])
                example_labels.extend([label]*3)
            for j, row in enumerate(table.rows[start:stop]):
                info, obj = text(row['information']), text(row['star_name'])
                match = pattern.match(info)
                if not match or text(row['fid_gr']) != 'zg':
                    raise ValueError(f'Metadatos inesperados: {info}')
                ra, dec = float(text(row['ra'])), float(text(row['dec']))
                if not np.isfinite([ra, dec]).all() or not (0 <= ra < 360 and -90 <= dec <= 90):
                    raise ValueError(f'Coordenadas inválidas: {info}')
                records.append({'sample_id': sample_id+j, 'label': label, 'source': path.relative_to(root).as_posix(),
                    'row': start+j, 'star_name': obj, 'object_id': '' if obj == 'no' else obj,
                    'information': info, 'exposure': match[1], 'date': match[2][:8], 'field': match[3],
                    'tile': f'{match[3]}_c{match[5]}_q{match[6]}', 'ra': ra, 'dec': dec,
                    'image_hash': hashlib.sha256(images[j].tobytes()).hexdigest(),
                    'invalid_pixels': int((~finite[j]).sum()), 'constant_channels': int(constant[j].sum())})
            sample_id += len(images)
            if start % 4096 == 0:
                print(f'Auditoría: {sample_id}/{total}', flush=True)
        stats.append(summary)
    cache.flush()
    del cache
    frame = pd.DataFrame(records)
    groups, pairs = related_groups(frame)
    frame['group'] = groups
    frame['split'] = assign_splits(frame, seed)
    assert frame.groupby('group')['split'].nunique().max() == 1
    frame.to_csv(out/'manifest.csv', index=False)
    (out/'preprocess.json').write_text(json.dumps(PREPROCESS, indent=2), encoding='utf-8')
    for split in ('train', 'val', 'test'):
        frame[frame.split == split].to_csv(out/f'{split}.csv', index=False)
    frame.groupby(['label', 'date']).size().rename('count').to_csv(root/'auditoria/dates.csv')
    frame.groupby(['label', 'field']).size().rename('count').to_csv(root/'auditoria/fields.csv')
    repeated = frame[frame.duplicated(['ra', 'dec'], keep=False)]
    repeated.to_csv(root/'auditoria/repeated_coordinates.csv', index=False)
    np.save(root/'auditoria/nearby_pairs.npy', pairs)
    report = {'seed': seed, 'total': total, 'sources': stats, 'preprocess': PREPROCESS,
        'split_counts': frame.groupby(['split', 'label']).size().unstack(fill_value=0).to_dict('index'),
        'groups': int(frame.group.nunique()), 'largest_group': int(frame.groupby('group').size().max()),
        'nearby_pairs_within_91_arcsec': len(pairs), 'exact_coordinate_repeated_rows': len(repeated),
        'exact_image_duplicate_rows': int(frame.image_hash.duplicated(keep=False).sum()),
        'grouping': 'Componentes conexas de mismo field+CCD+quadrant (todas las épocas), objeto, hash o separación <=91 arcsec. Sin metadatos como entrada.',
        'channel_order_evidence': 'TDIM=(3,63,63) => HWC; artículo 2412.02409v2 §4.1 declara science/reference/difference. Semántica compatible con visualización; no hay WCS ni etiqueta individual de canal en FITS.',
        'limitations': ['No garantiza independencia de referencias que se extiendan fuera del tile ni asociaciones no descritas por los metadatos.',
            'Sesgo entre clases por campos/fechas de adquisición; no equivale al flujo completo de alertas.',
            'Positivos restringidos a SNe de TNS; negativos con posible ruido de etiquetas.',
            'Astropy no disponible en esta sesión; lector estricto contrastado con estándar FITS y bytes.'],
        'manifest_sha256': hashlib.sha256((out/'manifest.csv').read_bytes()).hexdigest()}
    (root/'auditoria/resumen.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    plot_triplets(examples, example_labels, root/'auditoria/tripletes.png')
    (out/'COMPLETE').write_text(report['manifest_sha256'], encoding='ascii')
    print(json.dumps({k: report[k] for k in ('total', 'split_counts', 'groups', 'largest_group', 'nearby_pairs_within_91_arcsec')}, indent=2), flush=True)
    return report
