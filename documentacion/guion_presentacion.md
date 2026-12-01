## 1. Filtrar candidatos astronómicos con ViT (50 s)

La observación repetida del cielo produce candidatos que requieren decidir cuáles merecen revisión. Parte de las detecciones proviene de defectos de sustracción y del fondo. Este proyecto asigna una puntuación visual a candidatos ya recortados. Usé un Vision Transformer compacto, entrenado desde cero con tres canales científicos. El objetivo es priorizar revisión astronómica, sin afirmar que el modelo confirma una supernova. Presentaré la preparación de los datos, la arquitectura, la evaluación separada y sus fallos.

Fuentes: Liu et al. (2025), DOI 10.1051/0004-6361/202348581; README.md.

## 2. 43,000 tripletes de la banda g de ZTF (60 s)

Los datos proceden de ZTF-NEWg del trabajo de Liu y colaboradores. Hay treinta mil negativos y trece mil positivos. Cada ejemplo tiene ciencia, referencia y diferencia, con 63 por 63 píxeles por canal. No son imágenes RGB: el canal de diferencia ya viene del procesamiento astronómico y no lo reconstruí restando las otras imágenes. Los positivos son supernovas registradas en TNS. Los negativos fueron seleccionados entre detecciones candidatas y pueden contener algunas fuentes reales; la etiqueta es una referencia del dataset, no una verificación física independiente.

Fuentes: Liu et al., §2 y §4.1; auditoria/resumen.json; ejemplos de train.

## 3. Separar grupos relacionados antes de entrenar (60 s)

Una división aleatoria por filas podría colocar objetos relacionados o partes de la misma referencia a ambos lados. Construí componentes conexas usando campo, CCD y cuadrante, identidad del objeto, imágenes exactas y centros separados por hasta 91 segundos de arco. El radio supera la diagonal del recorte. Cada componente queda en una única partición. Encontré 4,733 pares vecinos. Verifiqué todos los píxeles y no hubo NaN, infinitos ni canales constantes. Esta separación reduce fuga observable, pero no elimina el sesgo entre procedencias de ambas clases ni sustituye una validación externa.

Fuentes: ztf/prepare.py: related_groups, assign_splits; tests/test_pipeline.py; auditoria/resumen.json.

## 4. Conservar el registro espacial y el signo (60 s)

A cada canal le asigné una escala robusta basada en MAD, con desviación estándar como alternativa cuando MAD es muy pequeña. Centro ciencia y referencia por su mediana. En diferencia no resto la mediana: mantengo el cero y el signo físicos. La transformación asinh comprime valores extremos y admite valores negativos. No ajusto estadísticas con test. Los flips horizontal y vertical se aplican de la misma forma en los tres canales. Evité colores RGB y recortes que destruyeran la correspondencia. No afirmo que todos los artefactos del detector sean invariantes a estas transformaciones; falta una ablación específica.

Fuentes: ztf/data.py: preprocess, augment_batch; pruebas de signo e igualdad caché/inferencia.

## 5. ViT compacto: 81 parches y cuatro bloques (75 s)

El parche de siete por siete divide exactamente el recorte: nueve parches por lado y 81 en total. Cada parche contiene 147 valores y se proyecta a dimensión 96. Agrego CLS y posiciones aprendidas, formando 82 tokens. Cada bloque normaliza y calcula Q, K y V para cuatro cabezas, de dimensión 24. Las similitudes entre consultas y claves ponderan los valores; luego hay una conexión residual. Otro LayerNorm y un MLP con GELU completan el bloque y otra residual. Después de cuatro bloques, el CLS normalizado produce un logit. Los tamaños son una adaptación propia, no el ViT grande del artículo ni una demostración de superioridad frente a CNN.

Fuentes: ztf/model.py: CompactViT, Attention, Block. Dosovitskiy et al. (2021), arXiv:2010.11929.

## 6. Entrenar con pérdida ponderada y validación (65 s)

La salida es un logit y uso BCEWithLogits para estabilidad numérica. El peso positivo es la razón entre negativos y positivos de entrenamiento: 2.3192. Esto aumenta el costo relativo de perder positivos; no añadí Focal Loss ni oversampling a la vez. Usé AdamW, warmup, descenso coseno, dropout y flips. Las curvas muestran aprendizaje rápido y luego una separación de pérdidas, por lo que no afirmo ausencia de sobreajuste. El checkpoint se eligió en la época 23 por AP de validación. Las treinta épocas acumularon 139.3 segundos en las etapas medidas; la primera fue más lenta por inicialización y lectura.

Fuentes: history.csv; provenance.json; ztf/train.py; Loshchilov y Hutter (2019), arXiv:1711.05101.

## 7. Prueba separada: F1 de 98.81% (75 s)

Una vez elegido el checkpoint, escogí el umbral que maximiza F1 en validación: 0.907804. Lo congelé antes de abrir prueba. En 6,239 candidatos hubo 1,911 verdaderos positivos, 30 falsos negativos, 16 falsos positivos y 4,282 verdaderos negativos. La precisión fue 99.17 por ciento y el recall 98.45. AP fue 0.9973 y se calcula sin un umbral fijo. Como referencia, una regla basada en el residual central obtuvo F1 de 87.08 por ciento; no es una comparación con otra red. Los intervalos bootstrap por grupo reflejan variación de esta prueba condicionada al modelo, no incertidumbre de otras épocas o telescopios.

Fuentes: evaluacion/metrics.json y test_predictions.csv; selection.json. AP: documentación oficial de sklearn.average_precision_score.

## 8. Cuatro aciertos de prueba (45 s)

Estos son cuatro aciertos de prueba, dos por clase. Los seleccioné al azar con semilla fija dentro de los aciertos, en lugar de escoger únicamente los de mayor confianza. Cada grupo contiene ciencia, referencia y diferencia, con la etiqueta, predicción y puntuación. La figura muestra entradas normalizadas. Los ejemplos sirven para reconocer los patrones que maneja el sistema, pero la valoración cuantitativa procede de todo el conjunto de prueba. Una puntuación alta no confirma la naturaleza física de la fuente.

Fuentes: evaluacion/criterio_ejemplos.txt; documentacion/figuras/aciertos_horizontal.png; selección de semilla 42.

## 9. Dos fallos que requieren revisión (65 s)

Aquí muestro el falso positivo y falso negativo de mayor confianza por tipo. En el falso positivo se ve un residual central positivo compacto; podría parecerse a una fuente real y también cabe la hipótesis de una etiqueta negativa ruidosa. En el falso negativo se aprecia un residual complejo con estructura negativa central y señal cercana. Podría confundirse con un defecto de sustracción. Son interpretaciones visuales, no causas verificadas. Harían falta revisión experta y datos adicionales para decidir. Estos fallos no se utilizaron para volver a ajustar el modelo después de examinar la prueba.

Fuentes: evaluacion/fallos.csv; IDs 18434 y 36215; etiquetas originales del dataset.

## 10. Resultado interno y límites de uso (45 s)

El resultado es un pipeline completo: audita datos, separa grupos, entrena un ViT desde cero y genera inferencia visual desde FITS. En esta partición logra F1 de 98.81 por ciento y mejora frente a una regla central. La principal limitación es que clase y procedencia están asociadas: negativos de una fecha y campos específicos frente a positivos de otras regiones y épocas. Antes de extrapolar harían falta datos externos más equilibrados, revisión de etiquetas, calibración y repeticiones con otras semillas. La contribución defendible es una evaluación interna reproducible; no una confirmación de supernovas ni una validación del flujo completo de alertas.

Fuentes: README.md; documentacion/articulo.md; Liu et al. §2 sobre sesgos. Resultados de una semilla, sin ablaciones ni validación externa.