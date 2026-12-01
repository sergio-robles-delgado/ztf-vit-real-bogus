# Guion de exposición: ZTF–ViT

10 diapositivas; duración orientativa: 10 minutos.

Clases: **0 = bogus (detección espuria)** y **1 = real (candidato positivo del conjunto)**. La red aprende patrones visuales y asigna una puntuación; el umbral produce la clase. La diferencia de imágenes ya es parte de la entrada.

## 1. Clasificación visual de candidatos ZTF

Tiempo sugerido: 50 segundos.

La red ayuda a priorizar la revisión de candidatos astronómicos. Aprende patrones visuales que permiten separar las dos etiquetas del conjunto: cero es bogus, una detección espuria; uno es real, un candidato positivo. En estos datos los positivos corresponden a supernovas registradas en TNS. Recibe tres recortes alineados: ciencia, referencia y diferencia, ya calculada antes de entrar al modelo. Produce una puntuación y un umbral la convierte en clase. Su utilidad es filtrar y ordenar candidatos para revisión humana. La puntuación no confirma por sí misma una supernova ni mejora las imágenes. El ejemplo de entrada procede del entrenamiento.

Fuentes y evidencia:
Liu et al. (2025), A&A 693 A105. https://doi.org/10.1051/0004-6361/202348581
Texto completo: https://arxiv.org/html/2412.02409v2
Datos y código: https://github.com/cherry0116/RB-C1000
Evidencia local: auditoria/resumen.json, datos_preparados/manifest.csv.
Imagen de entrada: datos_preparados/images.npy, sample_id=30000, partición train.

## 2. Datos y particiones por grupos

Tiempo sugerido: 70 segundos.

Usé ZTF-NEWg, publicado por Liu y colaboradores. Reúne 43 mil tripletes de la banda g: 30 mil negativos y 13 mil positivos. Los positivos corresponden a supernovas registradas en TNS y los negativos pueden contener algunas fuentes reales. Cada registro contiene ciencia, referencia y diferencia de 63 por 63 píxeles. Antes de dividir, uní recortes relacionados por campo, CCD y cuadrante, identificador de objeto, hash o centros próximos a 91 segundos de arco. Así obtuve 10 625 grupos y cada grupo queda completo en una partición. La tabla muestra los tamaños reales. Los negativos proceden de los campos 774 a 780 del 2 de enero de 2021, mientras los positivos abarcan otras épocas y regiones. Agrupar reduce fuga observable, pero no elimina ese sesgo de procedencia. Las clases son cero para bogus y uno para real; real es la etiqueta de este conjunto, no una confirmación física emitida por la red.

Fuentes y evidencia:
Liu et al. (2025), A&A 693 A105. https://doi.org/10.1051/0004-6361/202348581
Texto completo: https://arxiv.org/html/2412.02409v2
Datos y código: https://github.com/cherry0116/RB-C1000
Evidencia local: auditoria/resumen.json, datos_preparados/manifest.csv.
Agrupamiento: ztf/prepare.py. Recuentos: auditoria/resumen.json.

## 3. Preprocesamiento y aumento de datos

Tiempo sugerido: 65 segundos.

Trabajo con canales científicos, no con RGB. Centro ciencia y referencia en su mediana para reducir el nivel de fondo. En diferencia mantengo el centro en cero para conservar el signo físico de los residuales. La escala robusta es 1.4826 por MAD, con desviación estándar como alternativa si MAD es muy pequeña. Después limito a más o menos cien escalas y aplico asinh. La transformación comprime valores extremos y admite intensidades negativas. Calculo todo por ejemplo, sin ajustar estadísticas sobre prueba. La caché conserva float16 y la inferencia reproduce esa cuantización. Durante el entrenamiento aplico flips horizontal y vertical con probabilidad 0.5, usando la misma decisión en los tres canales. Esto mantiene su alineación. Queda pendiente medir por ablación si afecta artefactos orientados del detector.

Fuentes y evidencia:
Evidencia local: ztf/data.py, ztf/prepare.py, auditoria/resumen.json y datos_preparados/preprocess.json.

## 4. Un ViT compacto para recortes de 63 × 63

Tiempo sugerido: 75 segundos.

Elegí un transformador de visión para relacionar patrones entre parches que contienen los tres canales. El parche de siete por siete divide exactamente 63, así que produce nueve parches por lado y 81 en total. La proyección convierte los 147 valores de cada parche a dimensión 96. Agrego CLS y posiciones aprendidas para formar 82 tokens. Los cuatro bloques usan normalización previa, atención de cuatro cabezas de dimensión 24 y un MLP de 96 a 288 y de vuelta a 96. Cada subbloque tiene conexión residual y el MLP usa GELU. El CLS normalizado produce un logit. El modelo tiene 395 713 parámetros, dropout 0.1 y entrenamiento desde cero. La versión compacta se ajusta al tamaño de los recortes y al equipo de 6 GB. Es una adaptación propia del principio ViT. No probé superioridad frente a CNN: para ello haría falta entrenar otra arquitectura bajo el mismo protocolo. Durante el entrenamiento ajusta sus pesos para reconocer patrones que distinguen las etiquetas. La sigmoide convierte el logit en una puntuación y el umbral de validación produce cero o uno.

Fuentes y evidencia:
Dosovitskiy et al. (2021), An Image is Worth 16x16 Words. https://arxiv.org/abs/2010.11929
Evidencia local: ztf/model.py, config.json, experimentos/vit_base_seed42/provenance.json.

## 5. Pérdida y selección del modelo

Tiempo sugerido: 55 segundos.

La tarea es binaria y la red devuelve un logit. Por eso uso BCEWithLogits, que incorpora la sigmoide de manera numéricamente estable. El desbalance de entrenamiento da un peso positivo de 21 163 dividido por 9 125, igual a 2.3192. Así aumento el costo relativo de errores sobre positivos. No combino esa ponderación con oversampling o Focal Loss. Entrené con AdamW y batch 128. La validación seleccionó la época 23 por AP y después el umbral que maximiza F1, 0.907804. Ambos quedaron fijos antes de calcular la prueba. El valor sigmoide es una puntuación del modelo, sin calibración como probabilidad astronómica. En la fórmula y vale cero para bogus y uno para real. Se predice real cuando la puntuación alcanza el umbral fijado en validación.

Fuentes y evidencia:
Loshchilov y Hutter (2019), Decoupled Weight Decay Regularization. https://arxiv.org/abs/1711.05101
Evidencia local: ztf/train.py, experimentos/vit_base_seed42/history.csv, provenance.json, selection.json.
Selección: experimentos/vit_base_seed42/selection.json. Pérdida: ztf/train.py.

## 6. Entrenamiento y señales de sobreajuste

Tiempo sugerido: 60 segundos.

Estas curvas conservan los treinta puntos del historial real. La pérdida de entrenamiento baja de aproximadamente 0.469 a 0.018, mientras la validación termina alrededor de 0.046. Esa separación indica ajuste creciente al entrenamiento, aunque la AP de validación permanezca alta. No afirmo que eliminé el sobreajuste. El protocolo conserva la época 23, con AP de validación 0.998727. Usé tres épocas de warmup, descenso coseno, clipping de gradiente a 1.0 y precisión mixta. Las treinta épocas acumulan 139.3 segundos en entrenamiento y validación sobre la RTX 4050 Laptop de 6 GB. El tiempo excluye auditoría, preparación y elaboración de figuras. AP aquí significa Average Precision para una clasificación binaria, no mAP de detección.

Fuentes y evidencia:
Loshchilov y Hutter (2019), Decoupled Weight Decay Regularization. https://arxiv.org/abs/1711.05101
Evidencia local: ztf/train.py, experimentos/vit_base_seed42/history.csv, provenance.json, selection.json.
Los datos de ambas gráficas proceden íntegramente de history.csv. AP según sklearn.average_precision_score.

## 7. Retos de ingeniería y decisiones

Tiempo sugerido: 60 segundos.

El trabajo de ingeniería se concentró en la integridad de la entrada y la separación de datos. Primero, evité que componentes relacionadas cruzaran particiones mediante agrupamiento transitivo. Segundo, la falta de Astropy obligó a trabajar con un lector FITS limitado al esquema observado. Comprobé el orden de ejes contra lecturas de bytes big-endian. La comparación completa con Astropy sigue pendiente. Tercero, la caché preprocesada ocupa cerca de un gigabyte y la abro con memoria mapeada para acceder por muestra. Conservo float16 tanto en entrenamiento como en inferencia. Por último, las curvas muestran una brecha de pérdida. Usé dropout y flips, y seleccioné la época por AP de validación. Son medidas de control, no evidencia de que desaparezca la brecha. El registro no muestra falta de VRAM ni mode collapse, por lo que no los presento como problemas ocurridos.

Fuentes y evidencia:
Evidencia local: ztf/data.py, ztf/prepare.py, auditoria/resumen.json y datos_preparados/preprocess.json.
Lector: ztf/fits.py. Pruebas: tests/test_pipeline.py y tests/test_inference.py. Historial de ejecución: README.md y experimentos/vit_base_seed42/history.csv.

## 8. Resultados en prueba

Tiempo sugerido: 70 segundos.

La evaluación utiliza 6 239 candidatos y 1 594 grupos. El umbral de 0.907804 procede únicamente de validación. El F1 alcanza 98.81 por ciento y AP alcanza 99.73 por ciento. Precisión es 99.17 por ciento y recall 98.45 por ciento. La matriz contiene 4 282 verdaderos negativos, 16 falsos positivos, 30 falsos negativos y 1 911 verdaderos positivos. Como referencia, la media firmada del residual central siete por siete con su propio umbral de validación obtiene F1 de 87.08 por ciento. La mejora en esta partición es 11.73 puntos porcentuales. La exactitud de predecir siempre bogus sería 68.89 por ciento. MCC del ViT es 0.9828 y ROC-AUC es 0.9982. Con 300 remuestras bootstrap por grupos, el intervalo de AP es de 0.9953 a 0.9987 y el de F1 de 0.9840 a 0.9912. Estos intervalos condicionan al modelo y al umbral fijos, y no cubren variación entre semillas ni cambio de dominio. Las columnas nombran la clase predicha: bogus es cero y real es uno; las filas indican la etiqueta del conjunto.

Fuentes y evidencia:
Evidencia local: experimentos/vit_base_seed42/evaluacion/metrics.json, test_predictions.csv y criterio_ejemplos.txt.
AP: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
Referencia central: baseline_selection.json y apertura 7×7 de difference normalizado.

## 9. Demo visual: cuatro aciertos de prueba

Tiempo sugerido: 45 segundos.

Los cuatro ejemplos son aciertos del conjunto de prueba. Muestreé dos por clase con semilla 42, usando el mismo criterio guardado en el experimento. Cada grupo muestra ciencia, referencia y diferencia. Los dos superiores tienen etiqueta bogus y predicción cero. Los dos inferiores tienen etiqueta real y predicción uno. y representa la etiqueta del conjunto, pred la clasificación y s la puntuación sigmoide. Las intensidades provienen de la caché preprocesada. Para visualizar uso un rango simétrico por canal según el percentil 99.5 del valor absoluto. Rojo indica diferencia positiva y azul negativa. La visualización no cambia las entradas usadas para evaluar. Los aciertos ilustran el comportamiento, mientras que las métricas anteriores utilizan todos los ejemplos de prueba. Para presentar los ejemplos puede decirse: los dos superiores son detecciones espurias correctamente descartadas y los dos inferiores son candidatos reales correctamente reconocidos según las etiquetas.

Fuentes y evidencia:
Evidencia local: experimentos/vit_base_seed42/evaluacion/metrics.json, test_predictions.csv y criterio_ejemplos.txt.
AP: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
IDs 3417, 26867, 38288 y 30656. Píxeles: datos_preparados/images.npy.
Criterio y valores por ejemplo: documentacion/presentacion_final/evidence.json.

## 10. Casos de falla y alcance del resultado

Tiempo sugerido: 50 segundos.

Presento el falso positivo y el falso negativo de mayor confianza de cada tipo. En el ID 18434, un negativo del conjunto recibe una puntuación de aproximadamente 0.9999. El residual central compacto podría imitar una fuente real. Otra hipótesis es una etiqueta negativa ruidosa. En el ID 36215, un positivo recibe una puntuación de aproximadamente 0.0002. Su residual complejo, con componente negativa central y señal positiva próxima, podría confundirse con un defecto de sustracción. Estas interpretaciones necesitan revisión experta y no establecen la causa física. No usé estos casos para reajustar el modelo. Concluyo que el ViT discrimina bien en esta partición interna. Para valorar uso astronómico hacen falta datos externos más equilibrados, calibración, otras semillas y ablaciones. El clasificador prioriza candidatos recortados y su puntuación no confirma una supernova. Falso positivo significa que una etiqueta bogus se predice como real. Falso negativo significa que una etiqueta real se predice como bogus.

Fuentes y evidencia:
Evidencia local: experimentos/vit_base_seed42/evaluacion/metrics.json, test_predictions.csv y criterio_ejemplos.txt.
AP: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
Fallos: IDs 18434 y 36215. Limitaciones: README.md, articulo_ztf_vit_rmf.tex y Liu et al. §2.

