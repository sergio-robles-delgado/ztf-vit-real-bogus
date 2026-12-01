# ZTF Real vs. Bogus Vision Transformer (ViT)

**[English](#english) | [Español](#español)**

---

## English

**Author:** Sergio Bernardo Robles Delgado · **Dataset:** ZTF-NEWg (`g`-band)

This project implements a compact **Vision Transformer (ViT) from scratch** in PyTorch (`395,713` parameters) to separate real astronomical transient candidates from spurious detections (bogus) in pre-cropped `63x63` ZTF image triplets (`science`, `reference`, `difference`).

- **Repository contents:** PyTorch training/evaluation pipeline (`ztf/`, `proyecto.py`), exploratory notebook (`proyecto_final_ztf_vit.ipynb`), unit/scientific integrity tests (`tests/`), trained checkpoint (`experimentos/vit_base_seed42/best.pt`), evaluation plots (`experimentos/vit_base_seed42/`), paper (`articulo.pdf`), and defense slides (`defensa_ztf_vit_v2.pptx`).
- **Dataset & split:** `43,000` records (`30,000` bogus, `13,000` real) grouped into connected components (field+CCD+quadrant, object ID, exact hash, or distance `<= 91"`) to prevent spatial/object leakage across Train (`30,288`), Validation (`6,473`), and Test (`6,239`).
- **Architecture:** `81` patches of `7x7x3`, linear projection to `96` dims, `CLS` token + learned positional embeddings, `4` pre-LayerNorm Transformer blocks (`4` attention heads, MLP `96->288->96`, GELU, dropout `0.1`).
- **Observed internal test metrics** (epoch `23/30`, validation-frozen threshold `0.907804`, `6,239` test samples):
  - Average Precision: `99.73%` | Precision: `99.17%` | Recall: `98.45%` | F1: `98.81%` | Accuracy: `99.26%` (`FP = 16`, `FN = 30`).
- **Scope & limitations:** Internal group-split evaluation is not an external validation. Positives come from TNS supernovae across different dates and sky regions than the negatives (fields `774-780` on a single date), and the uncalibrated sigmoid score does not confirm supernovae or detect objects on full-frame images.

---

## Español

# Proyecto final: ViT para clasificación de candidatos ZTF

**Autor:** Sergio Bernardo Robles Delgado. Dataset: **ZTF-NEWg**, banda g.

Problema: priorizar candidatos astronómicos ya recortados para revisión humana,
separando la etiqueta real del conjunto de las detecciones espurias (bogus).
El sistema no confirma supernovas ni detecta objetos en una fotografía completa.
La única arquitectura neuronal es un **Vision Transformer compacto desde cero**.

## Ejecutar desde PowerShell

Desde esta carpeta, use el entorno virtual local de `tarea lara`:

```powershell
& '..\..\.venv\Scripts\python.exe' proyecto.py --help
& '..\..\.venv\Scripts\python.exe' -m unittest discover -s tests -v
```

Los datos ya preparados se reutilizan. La preparación no sobrescribe una carpeta
existente; los experimentos requieren nombres nuevos para evitar perder trabajo.

```powershell
# Solo en una copia nueva, sin datos_preparados:
& '..\..\.venv\Scripts\python.exe' proyecto.py preparar
# Entrenamiento nuevo (30 épocas máximas, parada temprana):
& '..\..\.venv\Scripts\python.exe' proyecto.py entrenar --run vit_nuevo_seed42
# Solo al terminar; congela umbral en validación y abre test una vez:
& '..\..\.venv\Scripts\python.exe' proyecto.py evaluar --run vit_nuevo_seed42
# Reanudar un entrenamiento interrumpido con la misma configuración:
& '..\..\.venv\Scripts\python.exe' proyecto.py entrenar --run vit_nuevo_seed42 --resume
```

Inferencia sobre un registro FITS crudo, con fila numerada desde cero:

```powershell
& '..\..\.venv\Scripts\python.exe' proyecto.py inferir --run vit_base_seed42 --fits '.\zg-20261116T175039Z-1-001\zg\new_real_zg.fits' --row 0 --output '.\demo\candidato_real_0.png'
```

También acepta `--npy triplete_crudo.npy`, con forma `(3,63,63)` o `(63,63,3)`
y canales science/reference/difference, en ese orden. No interprete un PNG RGB
como un triplete científico. La salida es una figura PNG y un JSON con etiqueta,
puntuación y umbral. La puntuación sigmoid **no está calibrada** como probabilidad
astronómica, especialmente porque se entrena con pérdida ponderada.

## Estructura

| Ruta | Contenido |
|---|---|
| `zg-20261116T175039Z-1-001/zg/` | FITS originales, solo lectura |
| `ztf/fits.py` | Lector FITS limitado al esquema observado, ejes explícitos |
| `ztf/prepare.py` | Auditoría, agrupamiento espacial y de metadatos, manifiestos |
| `ztf/data.py` | Normalización común a entrenamiento/inferencia y flips sincronizados |
| `ztf/model.py` | ViT: patch embedding, CLS, posición, atención y MLP |
| `ztf/train.py` | BCE ponderada, AdamW, warmup/coseno, AMP, checkpoints y curvas |
| `ztf/evaluate.py` | Umbral en validación, test, métricas, bootstrap y casos visuales |
| `ztf/infer.py` | Inferencia desde entradas astronómicas crudas |
| `config.json` | Hiperparámetros del experimento inicial |
| `datos_preparados/` | Caché float16, manifiestos CSV y descripción de normalización |
| `auditoria/` | Estadísticas, fechas/campos, relaciones espaciales, tripletes |
| `experimentos/` | Checkpoints, historial y resultados separados por ejecución |
| `documentacion/` | Explicación técnica, trazabilidad y preparación de entregables |
| `tests/` | Pruebas de integridad científica y del pipeline |

## Datos e independencia

Se verificaron 43,000 registros (30,000 bogus y 13,000 reales). Cada registro
incluye tres imágenes 63×63. `TDIM=(3,63,63)` en FITS se interpreta como NumPy
`(63,63,3)` y se transforma explícitamente a PyTorch `(3,63,63)`.

El orden science/reference/difference corresponde a la descripción del artículo
§4.1 y es compatible con la inspección visual. El FITS no proporciona nombres
individuales por canal ni WCS por recorte: no se atribuye una verificación
independiente de esa semántica al mero valor TDIM.

Antes de dividir se construyen componentes conexas que reúnen registros con
el mismo campo+CCD+cuadrante, objeto identificado, hash exacto o centros a ≤91″.
Esta distancia supera la diagonal de un recorte de 63×63 a 1.012″/píxel.
Todos los miembros de una componente quedan en una partición. La aproximación
es conservadora; no prueba independencia de todas las referencias sin WCS.
La selección de particiones usa solamente tamaños y etiquetas; no usa resultados
de modelos. El manifiesto tiene hash y la carga comprueba su integridad.

| Partición | Bogus | Real | Total |
|---|---:|---:|---:|
| Entrenamiento | 21,163 | 9,125 | 30,288 |
| Validación | 4,539 | 1,934 | 6,473 |
| Prueba | 4,298 | 1,941 | 6,239 |

No se encontraron píxeles no finitos, canales constantes ni imágenes exactamente
duplicadas. Hay seis pares con coordenadas exactamente repetidas, y 4,733 pares
a ≤91″; no equivalen a duplicados de imágenes y permanecen agrupados.

## Preprocesamiento y arquitectura

Por ejemplo/canal se calcula mediana y `s=1.4826*MAD`, con desviación estándar
como alternativa si MAD≈0 y mínimo 1e-6. Science/reference se centran por su
mediana. Difference **no se centra**, conservando su cero y signo físicos.
Se aplica `asinh(clip((x-centro)/s,-100,100))`. Es una decisión propia para
comprimir valores extremos, no una operación atribuida al artículo.
No se ajustan estadísticas con validación ni test. La caché usa float16, y la
inferencia reproduce esa cuantización. Píxeles aislados inválidos se sustituyen
por el centro definido; un canal sin datos válidos produce error explícito.

El aumento usa flips horizontal y vertical con probabilidad 0.5 por muestra,
compartidos por los tres canales. Preservan el registro espacial y la señal
central; su conveniencia para artefactos orientados es una hipótesis y debe
revisarse con una ablación independiente antes de afirmar invariancia física.
No se usan recortes, colores RGB ni rotaciones arbitrarias.

ViT: 81 parches 7×7×3 → proyección a 96 → token CLS + posición aprendida
(82 tokens) → 4 bloques pre-LayerNorm con 4 cabezas, MLP 96→288→96 y GELU
→ LayerNorm del CLS → logit. Dropout 0.1. **395,713 parámetros**.
La proyección Conv2d de kernel=stride=7 implementa una proyección lineal de cada
parche sin solapamiento; no es un backbone CNN. Las operaciones Q/K/V,
residuales y MLP están programadas explícitamente con primitivas PyTorch.

## Optimización y evaluación

Pérdida inicial única: BCEWithLogits, con peso positivo `n_bogus/n_real`
calculado **solo en entrenamiento** (~2.3192). No hay oversampling ni Focal Loss
simultáneos. AdamW, lr 3e-4, weight decay 0.01, batch 128, warmup de 3 épocas,
coseno hasta 5% de la tasa inicial y clipping de gradiente a 1.0. AMP en GPU.
Máximo 30 épocas y parada tras 7 sin mejora de AP de validación >1e-5.
Estos hiperparámetros son un punto de partida empírico, no valores óptimos
garantizados por una publicación. Las semillas se fijan; AMP/CUDA pueden no
ser reproducibles bit a bit entre equipos.

El checkpoint se elige por Average Precision de validación. El umbral maximiza
F1 de validación y luego queda congelado. Test no decide épocas, umbral ni
hiperparámetros. AP usa `sklearn.average_precision_score`: suma ponderada por
incrementos de recall, **no** integración trapezoidal. Se informa precision,
recall, F1, accuracy, MCC, ROC-AUC y matriz de confusión. Bootstrap de 300
remuestras por grupo para intervalos de AP/F1 condicionados al modelo entrenado;
no mide variación entre semillas ni corrige sesgos de adquisición.

Se añade un diagnóstico heurístico predefinido: residual firmado medio en la
apertura central 7×7 de difference, con umbral elegido en validación. Permite
comprobar cuánto aporta el modelo frente a una señal central simple. No es una
segunda arquitectura neuronal ni evidencia por sí solo de explicación causal.

## Límites que deben aparecer en la defensa

Los positivos corresponden a supernovas de TNS y no a todos los transitorios.
Los negativos pueden contener fuentes reales. Los negativos se recopilaron en
campos 774–780 en una sola fecha; los positivos abarcan otras fechas y regiones.
Agrupar recortes relacionados reduce fuga, pero **no elimina ese sesgo entre
clases**. Alto rendimiento interno no demuestra detección general en alertas,
confirmación de supernovas ni superioridad de ViT sobre CNN.

No se dispone de Astropy en este entorno y su instalación falló por resolución
de red. El lector propio rechaza formatos no soportados y se comprobó contra
bytes float32 big-endian y el estándar FITS. Queda pendiente una comparación
completa con Astropy cuando esté disponible; no se presenta como realizada.

## Fuentes primarias

- Liu et al. (2025), *Classification of real and bogus transients using active learning and semi-supervised learning*, A&A 693 A105. https://doi.org/10.1051/0004-6361/202348581 — datos, canales y sesgos. Texto v2: https://arxiv.org/html/2412.02409v2
- Código/datos del antecedente: https://github.com/cherry0116/RB-C1000 — su arquitectura es ResNet-18 con aprendizaje activo/semisupervisado; este proyecto es supervisado con ViT y otras particiones. Sus métricas no son una comparación experimental directa.
- Dosovitskiy et al. (2021), *An Image is Worth 16x16 Words*. https://arxiv.org/abs/2010.11929 — principio ViT. El modelo compacto y los parches 7×7 son adaptaciones propias.
- Estándar FITS 4.0, §7.3: https://fits.gsfc.nasa.gov/standard40/fits_standard40aa-le.pdf
- PyTorch, BCEWithLogitsLoss: https://pytorch.org/docs/2.5/generated/torch.nn.BCEWithLogitsLoss.html
- PyTorch, atención: https://pytorch.org/docs/2.5/generated/torch.nn.functional.scaled_dot_product_attention.html
- Scikit-learn, AP: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html

El artículo de 4–6 páginas y las 8–10 diapositivas deben basarse en las salidas
de `experimentos`, incluyendo cuatro aciertos, un fallo y las limitaciones.
