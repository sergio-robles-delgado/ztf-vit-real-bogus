# Artículo ZTF–ViT con plantilla RMF

El manuscrito principal es `articulo_ztf_vit_rmf.tex`. El PDF y todas sus fuentes
necesarias están directamente en esta carpeta. Los archivos del experimento y
los manuscritos anteriores dentro de `proyecto final/` se conservan.

## Compilar

Desde PowerShell, situado en esta carpeta:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\compilar_articulo_ztf_vit.ps1 -Offline
```

La primera compilación sin caché requiere red; en ese caso omita `-Offline`.
La opción `-ExecutionPolicy Bypass` afecta únicamente al proceso invocado y
no modifica la política del sistema. El compilador no utiliza shell escape.
El script deja PDF, `.aux`, `.log` y `.out` en la raíz y conserva los mensajes
de compilación para revisión.

La configuración Fontconfig portable está en `tools/fontconfig-ztf.conf`;
el script mantiene su caché en `tools/fontconfig-cache/`. La compilación
verificada terminó sin advertencias TeX y sin errores Fontconfig.

Si extrae solo el ZIP de fuentes en otro equipo, use una distribución LaTeX
instalada y ejecute dos veces:

```powershell
xelatex -interaction=nonstopmode -halt-on-error articulo_ztf_vit_rmf.tex
xelatex -interaction=nonstopmode -halt-on-error articulo_ztf_vit_rmf.tex
```

El ZIP de fuentes excluye el compilador, los paquetes Python, la caché TeX,
el dataset, los pesos y los resultados experimentales. Incluye las figuras
terminadas y todo el texto necesario para componer el artículo. Para usar
el script de auditoría hace falta conservar el proyecto original en su ruta.

La instalación portable está en `tools/tectonic-0.17.0/`. No se modificó PATH
ni se instaló software global. Su ZIP procede del release oficial:

https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0

SHA-256 del ZIP Windows x86_64:
`f61ce51f0b0ade1015b7de7ef368541c5424e9756ecbd0d7af97d6d48030845f`.

La caché se limita a `tools/tectonic-cache/`. En esta instalación Windows
falló el renombrado del índice descargado por un archivo en uso (error 32).
Una copia idéntica del índice temporal a su nombre final resolvió la
inicialización; se verificó su SHA-256 antes de continuar.

## Plantilla y procedencia

La guía oficial de Revista Mexicana de Física remite a la plantilla de su
equipo editorial:

- https://rmf.smf.mx/ojs/index.php/rmf/author-guidelines
- https://www.overleaf.com/latex/templates/template-revista-mexicana-de-fisica/qwvrqzsbdtfq

El código público del ejemplo se conserva en `tools/TemplateRMF_oficial.tex`
(Editorial Team RMF; CC BY 4.0). La descarga del paquete completo desde la
galería de Overleaf requiere cuenta. Para compilar localmente se recuperaron
`rmf-d.cls` y `rmfbib.sty` del paquete fuente público de arXiv:2112.15010,
donde los autores los distribuyen para procesar su contribución a RMF:

https://arxiv.org/src/2112.15010

La copia de ese paquete está en `tools/rmf_fuentes_arxiv_2112.15010.tar`.
Los dos archivos se extrajeron byte por byte y no se editaron. Se usa la clase
`rmf-d`, la composición `multicols`, Times, el estilo de captions RMF y las
referencias numeradas del ejemplo público. No se reconstruyó la apariencia
con ReportLab ni se modificaron los márgenes de la clase.

El manuscrito omite los paquetes didácticos `blindtext` y `minted` del ejemplo,
ya que no contiene texto ficticio ni listados de código. Se habilitó Babel para
el texto bilingüe y se añadieron hipervínculos, microtipografía y colocación de
figuras. La opción `es-nosectiondot` evita duplicar el punto que ya incluye
la numeración de la clase. Se usa `raggedbottom` para no estirar espacios al
cerrar columnas. Los campos editoriales indican “Manuscrito”; no se inventaron
volumen, DOI de publicación ni fechas de recepción o aceptación.

Las referencias se componen con `thebibliography`, alternativa admitida por
la plantilla. `referencias_ztf_vit.bib` conserva los metadatos para edición
o una futura migración a BibTeX; no se requiere ejecutar BibTeX.

Afiliación confirmada: CIMAT, Unidad Zacatecas. Domicilio verificado en
https://www.cimat.mx/nuestras-sedes/cimat-zacatecas/.
Correo proporcionado por el autor: sergio.robles@cimat.mx.
El autor indicó que no tiene ORCID. Falta ese identificador para un eventual
envío formal. Aquí se entrega un manuscrito académico y no se realiza un envío.

## Revisión editorial

Se realizó la revisión manual acordada, porque no hay una habilidad humanizer
instalada. Se eliminaron repeticiones, se precisaron unidades, se distinguió
AP de la integración trapezoidal y se mantuvieron los límites de adquisición,
etiquetas y generalización. No se generaron resultados experimentales nuevos.
El autor debe revisar y aprobar el texto antes de un eventual envío editorial.

## Figuras reproducibles y auditoría

Las cinco figuras `fig_ztf_01_...` a `fig_ztf_05_...` están en PDF vectorial
(incluyendo los píxeles originales en los paneles astronómicos) y PNG a 300 dpi.
No se usó generación de imágenes por IA.

| Figura | Fuente real, dentro de proyecto final/ |
|---|---|
| Arquitectura | config.json y ztf/model.py |
| Entrenamiento | experimentos/vit_base_seed42/history.csv |
| Matriz y precision–recall | evaluacion/test_predictions.csv, metrics.json y apertura central de la caché |
| Cuatro aciertos | Predicciones congeladas y datos_preparados/images.npy |
| Dos fallos | Predicciones congeladas y la misma caché |

El script `verificar_articulo_ztf_vit.py` no importa el entrenamiento ni carga
checkpoints. Abre la caché con `mmap_mode="r"`. Recalcula métricas y bootstrap
en memoria sin reemplazar los archivos originales. El informe es
`auditoria_articulo_ztf_vit.json`.

```powershell
& '..\.venv\Scripts\python.exe' -B .\verificar_articulo_ztf_vit.py verify
& '..\.venv\Scripts\python.exe' -B .\verificar_articulo_ztf_vit.py figures
& '..\.venv\Scripts\python.exe' -B .\verificar_articulo_ztf_vit.py pdf
& '..\.venv\Scripts\python.exe' -B .\verificar_articulo_ztf_vit.py integrity
& '..\.venv\Scripts\python.exe' -B .\verificar_articulo_ztf_vit.py package
```

`verify` exige NumPy, pandas y scikit-learn del entorno Python 3.12 del
directorio padre, y genera `metricas_ztf_vit.tex` solo tras las comprobaciones.
`figures` también requiere Matplotlib. `pdf` usa pypdf y PyMuPDF, instalados
solo en `tools/pdf-python/`, y renderiza a `tmp/pdfs/ztf_rmf/`. La revisión
visual debe repetirse si se modifica el texto.

`snapshot` creó la línea base una vez antes de modificar el proyecto; se
rehúsa a sobrescribirla. Incluye hashes SHA-256 de FITS, caché, manifiestos,
auditoría original, código, pesos y resultados.

`package` genera el ZIP de fuentes y `inventario_entrega_ztf_vit.json`,
que lista los archivos entregados con hashes, además de herramientas,
respaldo e intermediarios. Comprueba CRC y contenido byte por byte del ZIP.

## Respaldo y reversión

`respaldo_manuscrito_20261116_pre_rmf/` conserva seis archivos previos con sus
rutas relativas:

- `articulo.md`
- `articulo.pdf`
- `documentacion/articulo.md`
- `documentacion/articulo.pdf`
- `documentacion/article_pages.json`
- `scripts/build_article_pdf.py`

No es necesario restaurarlos para volver a la versión anterior: los originales
permanecen en `proyecto final/`. Abra esa versión con:

```powershell
Invoke-Item -LiteralPath '.\proyecto final\articulo.pdf'
```

Si en el futuro modifica los originales y desea restaurarlos, respalde primero
esa versión posterior y copie exclusivamente los seis archivos anteriores desde
`respaldo_manuscrito_20261116_pre_rmf/` a las rutas homónimas de
`proyecto final/`. Esa restauración sobrescribiría archivos y no se ejecuta
automáticamente.
