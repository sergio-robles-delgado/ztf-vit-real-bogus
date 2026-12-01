# Trazabilidad de los lineamientos

| Requisito | Evidencia actual |
|---|---|
| Dataset nuevo del curso | ZTF-NEWg, independiente de prácticas previas |
| Arquitectura avanzada | ViT desde cero en ztf/model.py |
| Auditoría/limpieza | auditoria/resumen.json, dates.csv, fields.csv |
| DataLoaders y normalización | ztf/data.py y ztf/train.py |
| Data Augmentation justificado | Flips sincronizados; limitación por orientación documentada |
| Entrenamiento y curvas | 30 épocas, history.csv y curvas.png |
| Métricas avanzadas | AP, F1, MCC, ROC-AUC, PR, matriz y bootstrap |
| Inferencia visual cruda | proyecto.py inferir y demo/candidato_real_0.png |
| Cuatro aciertos | evaluacion/aciertos.png y figuras/aciertos_horizontal.png |
| Caso de falla | FP y FN documentados; hipótesis explícitas |
| Artículo 4–6 páginas | articulo.md y articulo.pdf de seis páginas |
| Abstract y Resumen | Primera página del artículo |
| Defensa de 10 minutos | 10 diapositivas y notas de exposición |
| Cero código en diapositivas | Diagramas, fórmulas, tablas y figuras |
| Comprensión para Q&A | guia_defensa.md y notebook comentado |

Los pendientes científicos están separados de los resultados ejecutados en la
guía de defensa. No se prometen puntos de la rúbrica ni generalización externa.
