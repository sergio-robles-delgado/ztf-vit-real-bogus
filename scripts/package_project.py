"""Paquete pequeño con evidencias; excluye datos crudos, caché y entornos."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
destination = ROOT/'entrega_proyecto_ztf_vit.zip'
if destination.exists():
    raise FileExistsError('El paquete ya existe; conservarlo y usar otro nombre para una revisión')
files = {}
for path in ROOT.iterdir():
    if path.is_file() and path.suffix in ('.py', '.json', '.md', '.cmd', '.txt', '.ipynb'):
        files[path.relative_to(ROOT).as_posix()] = path
for folder in ('ztf', 'tests', 'scripts', 'auditoria', 'documentacion', 'demo', 'experimentos'):
    for path in (ROOT/folder).rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts or 'node_modules' in path.parts:
            continue
        if path.name in ('last.pt', 'defensa_ztf_vit.pptx', 'publish_validated.mjs') or path.suffix == '.tmp':
            continue
        files[path.relative_to(ROOT).as_posix()] = path
for path in (ROOT/'datos_preparados').iterdir():
    if path.is_file() and path.name != 'images.npy':
        files['referencia/manifiestos/'+path.name] = path
manifest = {name: {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in sorted(files.items())}
with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for name, path in sorted(files.items()):
        archive.write(path, arcname=name)
    archive.writestr('CONTENIDO_Y_HASHES.json', json.dumps(manifest, indent=2, ensure_ascii=False))
with zipfile.ZipFile(destination) as archive:
    bad = archive.testzip()
    if bad:
        raise ValueError(f'Error CRC en {bad}')
print(json.dumps({'path': str(destination), 'files': len(files)+1, 'bytes': destination.stat().st_size,
                  'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}, indent=2))
