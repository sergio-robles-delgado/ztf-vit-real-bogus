# Código central agrupado para defensa — Proyecto ZTF ViT

> [!IMPORTANT]
> Esta carpeta reúne **copias de consulta con notas al inicio** de todo el código central y las pruebas del proyecto para tenerlas a mano durante preguntas del profesor.
> Los archivos originales en la raíz (`proyecto.py`, `config.json`), `ztf/` y `tests/` permanecen intactos para no romper las importaciones ni alterar los hashes SHA-256 registrados en `experimentos/vit_base_seed42/provenance.json`.

## Orden recomendado para explicar el código

1. **`proyecto.py`** — Punto de entrada CLI (`preparar`, `entrenar`, `evaluar`, `inferir`).
2. **`config.json`** — Hiperparámetros del modelo, entrenamiento y selección (`seed=42`, `patch_size=7`, `dim=96`, `depth=4`, `heads=4`).
3. **`fits.py`** *(original: `ztf/fits.py`)* — Lector FITS binario sin Astropy; convierte `star_stamp` de `(63, 63, 3)` (HWC) a `(3, 63, 63)` (CHW).
4. **`prepare.py`** *(original: `ztf/prepare.py`)* — Auditoría de los 43,000 tripletes, agrupación por componentes conexas (`UnionFind` + `cKDTree` a ≤ 91″, `tile`, `object_id`, `image_hash`) y división sin fuga en `train`/`val`/`test`.
5. **`data.py`** *(original: `ztf/data.py`)* — Preprocesamiento compartido (`mediana/MAD`, conservando el cero físico en `difference`, + `asinh(clip(z, -100, 100))`), `Dataset` `Triplets` y flips H/V sincronizados (`augment_batch`).
6. **`model.py`** *(original: `ztf/model.py`)* — **Núcleo neuronal (`CompactViT`, 395,713 parámetros)**:
   `(B, 3, 63, 63)` → `Conv2d(3, 96, 7, 7)` → `(B, 81, 96)` → `+ CLS + posición` → `(B, 82, 96)` → `4 × Block (pre-LN, 4 cabezas, MLP 96→288→96 GELU)` → `LN(CLS)` → `Linear(96, 1)` → logit `(B,)`.
7. **`train.py`** *(original: `ztf/train.py`)* — `BCEWithLogitsLoss(pos_weight≈2.3192)`, `AdamW`, warmup (3 épocas) + coseno, AMP, grad clip `1.0`, parada temprana y guardado de `best.pt` por AP en validación.
8. **`evaluate.py`** *(original: `ztf/evaluate.py`)* — Umbral por máximo F1 solo en validación (`0.907804`), evaluación congelada única en `test`, bootstrap por grupo (300 remuestras) y línea base `central_residual` (7×7 central en `difference`).
9. **`infer.py`** *(original: `ztf/infer.py`)* — Inferencia sobre un candidato FITS o NPY aplicando exactamente la misma cuantización `float16` que la caché de entrenamiento.
10. **`test_pipeline.py` y `test_inference.py`** *(originales en `tests/`)* — Verificación de bytes FITS, no fuga entre particiones, paridad caché/inferencia y reproducibilidad del umbral.

## Comandos ejecutables (desde la carpeta raíz del proyecto)

```powershell
& '..\..\.venv\Scripts\python.exe' -m unittest discover -s tests -v
& '..\..\.venv\Scripts\python.exe' proyecto.py inferir --run vit_base_seed42 --fits '.\zg-20261116T175039Z-1-001\zg\new_real_zg.fits' --row 0 --output '.\demo\candidato_demo.png'
```
