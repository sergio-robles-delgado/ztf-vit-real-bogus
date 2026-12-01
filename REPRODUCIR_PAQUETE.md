# Reproducir el paquete entregable

En la carpeta original del proyecto ya están los FITS y la caché preparada.
Abre `proyecto_final_ztf_vit.ipynb` con el kernel **Python (tarea lara GPU)**.
`Ver_Demo.cmd` realiza una inferencia nueva y abre la figura. `Entrenar.cmd`
crea un experimento nuevo y nunca reemplaza el primero.

El ZIP incluye código, notebook ejecutado, pesos seleccionados, manifiestos de
referencia, figuras, métricas, artículo y presentación. Excluye los FITS (~2 GB),
la caché reconstruible (~1 GB) y el entorno virtual.

Para reconstruirlo en otra carpeta:

1. Usa Python 3.12 y un entorno virtual local; instala `requirements.lock.txt`.
2. Coloca los dos FITS originales bajo `zg-20261116T175039Z-1-001/zg/`.
3. Ejecuta `python proyecto.py preparar`. Esta operación genera la caché y
   los manifiestos; no modifica los FITS. No crees `datos_preparados` antes.
4. Compara el SHA-256 del manifiesto recién generado con
   `referencia/manifiestos/COMPLETE` y revisa la auditoría. Los manifiestos del
   ZIP son referencias conservadas, no una caché de imágenes.
5. Para reproducir el entrenamiento usa un nombre nuevo:
   `python proyecto.py entrenar --run vit_reproduccion_seed42`.
6. Cuando termine: `python proyecto.py evaluar --run vit_reproduccion_seed42`.

La lectura FITS implementada soporta estrictamente el esquema ZTF inspeccionado.
No hace falta Astropy para ejecutar esta versión. El contraste con Astropy,
otras semillas, ablaciones y evaluación externa siguen pendientes.

`documentacion/articulo.md` es editable; `articulo.pdf` tiene seis páginas.
`documentacion/defensa_ztf_vit_v2.pptx` es la presentación vigente de diez
diapositivas con notas. `guia_defensa.md` relaciona preguntas con funciones
del código y `guion_presentacion.md` distribuye diez minutos de exposición.

La generación opcional de PDF/PPTX utiliza las dependencias de documentos del
entorno de autoría; no son necesarias para entrenar o inferir con el modelo.
No se garantiza identidad bit a bit entre GPUs o versiones CUDA.
