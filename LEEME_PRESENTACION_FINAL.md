# Presentación final ZTF–ViT

Abra [presentacion_ztf_vit_final.pptx](presentacion_ztf_vit_final.pptx) en PowerPoint.
Contiene diez diapositivas en formato 16:9 y notas del expositor para diez minutos.
El [guion editable](guion_presentacion_final.md) contiene las mismas notas.

## Narrativa

| Diapositiva | Contenido |
|---|---|
| 1 | Problema real e importancia de priorizar la revisión astronómica |
| 2 | Fuente, tamaño, clases, particiones por grupos y sesgos del dataset |
| 3 | Normalización y aumentos, con la razón de cada decisión |
| 4 | Arquitectura ViT y sus adaptaciones al recorte de 63 × 63 |
| 5 | Justificación de BCE ponderada y selección con validación |
| 6 | Curvas de pérdida y AP de las treinta épocas |
| 7 | Retos reales de ingeniería y medidas aplicadas |
| 8 | Métricas de prueba, comparación con residual central y matriz de confusión |
| 9 | Cuatro aciertos de prueba, dos de cada clase |
| 10 | Falso positivo y falso negativo, hipótesis de falla y conclusiones |

## Qué puede modificar

Los textos, las seis tablas y el diagrama de arquitectura son objetos nativos
de PowerPoint. Las dos gráficas de entrenamiento también son nativas e incluyen
libros de datos incrustados para editar sus valores. Los recortes astronómicos
son imágenes individuales que puede mover o redimensionar.

Las curvas proceden del historial guardado. Sus valores de visualización usan
ocho decimales para mantener compatibilidad con la precisión de Excel.
El archivo history.csv original conserva todos sus dígitos.
Las métricas del estudio permanecen en sus JSON originales.

Las notas incluyen la explicación de cada diapositiva, tiempos sugeridos y
fuentes científicas. Las causas propuestas para los fallos se presentan como
hipótesis que requieren revisión experta.

## Archivos y versiones

- Presentación para usar: presentacion_ztf_vit_final.pptx
- Guion: guion_presentacion_final.md
- Datos y recortes de la presentación: documentacion/presentacion_final/
- Generador: scripts/presentation/build_final_deck.mjs
- Extracción de evidencia: scripts/presentation/prepare_slide_evidence.py

La presentación anterior defensa_ztf_vit_v2.pptx se conserva. Puede volver a ella
abriendo ese archivo. El artículo, el dataset, los pesos y los resultados del
experimento no se modificaron.
