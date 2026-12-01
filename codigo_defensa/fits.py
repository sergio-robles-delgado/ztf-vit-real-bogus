# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: ztf/fits.py)
# Qué hace: Lector FITS binario estricto y de solo lectura para las tablas ZTF-NEWg,
#           implementado sin Astropy.
# Clave para el profesor:
#   - Exige HDU primario vacío (SIMPLE=T, NAXIS=0) y una BINTABLE fija sin heap
#     ni escalado (TSCAL=1, TZERO=0), leída con np.memmap.
#   - Convierte star_stamp de big-endian float32 (>f4) en orden FITS/NumPy HWC
#     (63, 63, 3) a formato PyTorch CHW (3, 63, 63) mediante moveaxis.
# ==============================================================================

"""Lector estricto de las tablas FITS ZTF-NEWg, sin escribir los originales.

Soporta solamente un HDU primario vacío seguido de una BINTABLE sin escalado,
columnas fijas A/E/D/J/K/I/B y TDIM. No es un reemplazo general de Astropy.
FITS almacena el primer eje de TDIM más rápido: (3,63,63) -> NumPy (63,63,3).
"""
import re
from pathlib import Path
import numpy as np


def read_header(stream):
    header = {}
    for _ in range(128):
        block = stream.read(2880)
        if len(block) != 2880:
            raise ValueError('Cabecera FITS incompleta')
        for i in range(0, 2880, 80):
            card = block[i:i+80].decode('ascii')
            key = card[:8].strip()
            if key == 'END':
                return header
            if card[8:10] != '= ':
                continue
            value = card[10:].strip()
            if value.startswith("'"):
                match = re.match(r"'((?:[^']|'')*)'", value)
                if not match:
                    raise ValueError(f'Cadena FITS inválida: {key}')
                value = match[1].replace("''", "'").strip()
            else:
                value = value.split('/')[0].strip()
                if value in ('T', 'F'):
                    value = value == 'T'
                else:
                    value = float(value.replace('D', 'E')) if any(c in value for c in '.ED') else int(value)
            header[key] = value
    raise ValueError('Cabecera demasiado larga')


def text(value):
    return bytes(value).split(b'\0', 1)[0].decode('ascii').strip() if isinstance(value, (bytes, np.bytes_)) else str(value).strip('\0 ')


class ZTFTable:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open('rb') as stream:
            primary = read_header(stream)
            if primary.get('SIMPLE') is not True or primary.get('NAXIS') != 0:
                raise ValueError('Se requiere un primario FITS vacío')
            h = self.header = read_header(stream)
            self.offset = stream.tell()
        if h.get('XTENSION') != 'BINTABLE' or h.get('PCOUNT') != 0 or h.get('GCOUNT') != 1:
            raise ValueError('Se requiere BINTABLE de longitud fija, sin heap')
        names, formats, offsets, offset = [], [], [], 0
        types = {'E': '>f4', 'D': '>f8', 'J': '>i4', 'K': '>i8', 'I': '>i2', 'B': 'u1'}
        for k in range(1, h['TFIELDS']+1):
            if h.get(f'TSCAL{k}', 1) != 1 or h.get(f'TZERO{k}', 0) != 0:
                raise ValueError('Escalado de columnas no soportado')
            match = re.fullmatch(r'(\d*)([AEDJKIB])', h[f'TFORM{k}'])
            if not match:
                raise ValueError(f'TFORM no soportado: {h[f"TFORM{k}"]}')
            count, kind = int(match[1] or 1), match[2]
            if kind == 'A':
                dtype = np.dtype(f'S{count}')
            else:
                shape = (count,) if count > 1 else ()
                if f'TDIM{k}' in h:
                    dims = tuple(int(n) for n in re.findall(r'\d+', h[f'TDIM{k}']))
                    if np.prod(dims) != count:
                        raise ValueError('TDIM no coincide con TFORM')
                    shape = dims[::-1]
                dtype = np.dtype((types[kind], shape)) if shape else np.dtype(types[kind])
            names.append(h[f'TTYPE{k}'])
            offsets.append(offset)
            formats.append(dtype)
            offset += dtype.itemsize
        if offset != h['NAXIS1']:
            raise ValueError('Tamaño de fila incoherente')
        if self.path.stat().st_size < self.offset + h['NAXIS1']*h['NAXIS2']:
            raise ValueError('Archivo truncado')
        dtype = np.dtype({'names': names, 'formats': formats, 'offsets': offsets, 'itemsize': offset})
        self.rows = np.memmap(self.path, mode='r', offset=self.offset, shape=(h['NAXIS2'],), dtype=dtype)
        if 'star_stamp' not in names or self.rows['star_stamp'].shape[1:] != (63, 63, 3):
            raise ValueError('Se esperaba star_stamp con ejes NumPy (63,63,3)')

    def __len__(self):
        return len(self.rows)

    def images(self, selection):
        # Conversión explícita HWC -> CHW y big-endian -> float32 nativo.
        raw = np.asarray(self.rows['star_stamp'][selection], dtype=np.float32)
        return np.moveaxis(raw, -1, -3).copy()
