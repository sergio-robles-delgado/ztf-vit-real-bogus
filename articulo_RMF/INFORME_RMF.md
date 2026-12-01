# Entrega del artículo ZTF–ViT

Fecha: 16 de noviembre de 2026.

## 1. Cambios realizados

Se creó un manuscrito RMF de seis páginas con revisión editorial manual,
título y resumen bilingües, afiliación CIMAT Unidad Zacatecas, correo confirmado,
cinco figuras científicas y referencias numeradas con enlaces. Se conservó la
versión avanzada previa de 2102 palabras como punto de partida y se desarrollaron
la notación matemática, la evaluación y las limitaciones.

El PDF principal es `articulo_ztf_vit_rmf.pdf`. Las fuentes editables principales
son `articulo_ztf_vit_rmf.tex`, `referencias_ztf_vit.bib` y
`metricas_ztf_vit.tex`, con `rmf-d.cls` y `rmfbib.sty` sin modificar.

Figuras creadas, cada una en PDF y PNG:

- `fig_ztf_01_arquitectura`
- `fig_ztf_02_entrenamiento`
- `fig_ztf_03_evaluacion`
- `fig_ztf_04_aciertos`
- `fig_ztf_05_fallos`

También se crearon `verificar_articulo_ztf_vit.py`,
`compilar_articulo_ztf_vit.ps1`, `auditoria_articulo_ztf_vit.json`,
`LEEME_RMF.md`, este informe, el inventario
`inventario_entrega_ztf_vit.json` y el paquete
`fuentes_articulo_ztf_vit_rmf.zip`.
El inventario contiene la lista exacta de fuentes y sus hashes.
Los intermediarios son `articulo_ztf_vit_rmf.aux`, `.log`, `.out` y seis PNG
de revisión bajo `tmp/pdfs/ztf_rmf/`. Las herramientas y cachés están en
`tools/`. Se verificaron ejecución de comandos, lectura y escritura en la raíz.

No se modificó ningún archivo anterior de `proyecto final/`.

## 2. Verificación real

- Compilación con Tectonic 0.17.0 local: código de salida 0.
- Recompilación `-Offline`: código 0; usa únicamente recursos ya almacenados.
- PDF abierto con pypdf y PyMuPDF: seis páginas, texto extraíble y metadatos del autor.
- Inspección visual de las seis páginas renderizadas: texto, tablas, cinco figuras,
  ecuaciones, encabezados y referencias legibles, sin recortes o superposiciones observados.
- Log final sin advertencias reales de TeX, cajas desbordadas, caracteres ausentes
  ni referencias indefinidas. La línea que describe el paquete `infwarerr` es
  informativa y no es una advertencia.
- 32 comprobaciones independientes sobre CSV/JSON/caché guardados: correctas.
  Se recalcularon métricas del ViT y de la regla central, ambos umbrales de validación,
  la época seleccionada, los conteos de partición y los intervalos bootstrap.
  Las métricas numéricas concuerdan dentro de tolerancia absoluta de `2e-7`,
  que contempla el redondeo de puntuaciones al guardarlas en CSV.
- Integridad SHA-256: 50 archivos protegidos sin cambios, incluidos FITS,
  imágenes preparadas, manifiestos, pesos, código y resultados.
- Los seis archivos originales del manuscrito y generador coinciden byte por byte
  con su respaldo.
- `rmf-d.cls` y `rmfbib.sty` coinciden byte por byte con el paquete fuente
  del que se extrajeron.
- AST del script Python válido. El script PowerShell de compilación se ejecutó.
- El paquete de fuentes se verifica por CRC y comparación de cada archivo incluido.

| Métrica de prueba | Valor guardado y comprobado |
|---|---:|
| Ejemplos / grupos | 6239 / 1594 |
| AP | 0.9972541249807183 |
| Precision | 0.9916969382459782 |
| Recall | 0.9845440494590417 |
| F1 | 0.9881075491209927 |
| Accuracy | 0.9926270235614681 |
| MCC | 0.9827785461237893 |
| ROC-AUC | 0.9982165242738975 |
| TN / FP / FN / TP | 4282 / 16 / 30 / 1911 |
| Umbral ViT de validación | 0.9078037738800049 |
| Época seleccionada | 23 de 30 |
| F1 del residual central | 0.8707616707616708 |

Estas comprobaciones reutilizan las salidas congeladas. No se ejecutaron
entrenamiento, inferencia ni el comando original de evaluación; no se eligieron
hiperparámetros con prueba.

## 3. Decisiones técnicas

Se usó la clase RMF y su composición de dos columnas. La fuente pública del
ejemplo editorial se conservó; la clase y su soporte se obtuvieron de un
paquete fuente de arXiv. La procedencia exacta está documentada en `LEEME_RMF.md`.
La bibliografía manual sigue una de las alternativas del ejemplo oficial;
el archivo BibTeX se conserva como metadatos editables.

Las cifras del manuscrito se insertan mediante macros generadas solo después
de verificar los resultados. Las figuras se reconstruyen con Matplotlib y
datos reales. Se preservan el criterio de selección de aciertos y fallos,
el signo de diferencia y las limitaciones de los estiramientos de visualización.

La revisión de redacción fue manual, según la alternativa aceptada al no
existir humanizer instalado. El flujo de la habilidad PDF aportó la
compilación seguida de renderizado y revisión visual de todas las páginas.

## 4. Pendientes y limitaciones

El autor indicó que no tiene ORCID; falta ese identificador para una solicitud
formal de publicación. El texto no ha sido enviado a RMF. Una revisión y las
declaraciones editoriales del autor siguen siendo necesarias antes de enviarlo.

Los sesgos de campos y fechas, el ruido de etiquetas, la única semilla, la falta
de ablaciones y evaluación externa, y el contraste pendiente con Astropy se
mantienen explícitos. No se afirma generalización a alertas reales ni
superioridad de ViT sobre una CNN.

## 5. Uso y reversión

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\compilar_articulo_ztf_vit.ps1 -Offline
& '..\.venv\Scripts\python.exe' -B .\verificar_articulo_ztf_vit.py integrity
```

El PDF anterior sigue disponible sin restaurar nada:

```powershell
Invoke-Item -LiteralPath '.\proyecto final\articulo.pdf'
```

Respaldo adicional: `respaldo_manuscrito_20261116_pre_rmf/`, con los seis
archivos previos enumerados en `LEEME_RMF.md`. No existe repositorio Git en esta
carpeta; la reversión se basa en conservar los originales y esas copias.
