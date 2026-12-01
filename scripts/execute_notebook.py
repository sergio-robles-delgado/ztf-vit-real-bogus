"""Ejecuta celdas con IPython local y captura salidas sin un servidor Jupyter."""
import os
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
path = ROOT/'proyecto_final_ztf_vit.ipynb'
nb = nbformat.read(path, as_version=4)
shell = InteractiveShell.instance()
count = 0
for cell in nb.cells:
    if cell.cell_type != 'code':
        continue
    count += 1
    print(f'Ejecutando celda {count}', flush=True)
    with capture_output(stdout=True, stderr=True, display=True) as captured:
        result = shell.run_cell(cell.source, store_history=False)
    if result.error_before_exec or result.error_in_exec:
        raise RuntimeError(f'Falló la celda {count}: {result.error_before_exec or result.error_in_exec}')
    outputs = []
    if captured.stdout:
        outputs.append(nbformat.v4.new_output('stream', name='stdout', text=captured.stdout))
    if captured.stderr:
        outputs.append(nbformat.v4.new_output('stream', name='stderr', text=captured.stderr))
    for rich in captured.outputs:
        outputs.append(nbformat.v4.new_output('display_data', data=rich.data, metadata=rich.metadata))
    cell.outputs = outputs
    cell.execution_count = count
nbformat.validate(nb)
nbformat.write(nb, path)
print(f'Notebook completo: {count} celdas ejecutadas y guardadas.', flush=True)
