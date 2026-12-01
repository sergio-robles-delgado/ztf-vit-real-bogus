# Clasificación visual de candidatos de supernova y detecciones espurias en ZTF mediante un Vision Transformer compacto

Sergio Bernardo Robles Delgado | Proyecto final de Visión Computacional | 16 de noviembre de 2026

### Abstract

We evaluate a compact Vision Transformer trained from scratch to classify astronomical candidate cutouts in ZTF-NEWg. Each example contains science, reference and difference images. The 43,000 triplets were audited and split by connected groups combining detector tiles, object identifiers, exact image hashes and spatial proximity. The test set contains 6,239 candidates. Validation alone selected the checkpoint and decision threshold. Test average precision was 0.9973 and F1 was 0.9881. A central-residual heuristic achieved F1=0.8708. These results support internal classification performance, but acquisition biases and uncertain negative labels prevent extrapolation to a general astronomical alert stream.

### Resumen

Se implementó un ViT compacto para clasificar tripletes astronómicos de banda g como candidatos reales del conjunto o detecciones espurias. La auditoría cubrió todos los píxeles de 43,000 registros. Se generaron particiones por grupos relacionados, se conservó el signo del canal de diferencia y se evaluó un modelo de 395,713 parámetros. En prueba se obtuvo F1 de 98.81% y recall de 98.45%. Se documentan aciertos, errores y límites de las etiquetas. El sistema prioriza recortes para revisión; no confirma supernovas ni localiza objetos en campos completos.

### 1. Introducción

La observación repetida del cielo produce candidatos cuya variación de brillo puede requerir seguimiento. La inspección manual de cada detección limita la rapidez de selección. Diferencias de imágenes, defectos de sustracción y variaciones del fondo también generan candidatos espurios [1]. La tarea estudiada consiste en asignar una puntuación visual a un candidato previamente recortado, utilizando su observación reciente, su referencia y la imagen de diferencia suministrada.

Se eligió ViT [2] porque permite aprender relaciones entre parches de los tres canales mediante atención. Esta capacidad constituye una motivación arquitectónica, no una prueba de superioridad frente a redes convolucionales. El alcance experimental es entrenar y evaluar un ViT supervisado compacto con datos de un conjunto nuevo respecto de las prácticas del curso. No se reproduce la estrategia activa y semisupervisada de RB-C1000 ni se comparan directamente sus métricas publicadas con las obtenidas aquí.

## 2. Datos y preparación

### 2.1. Naturaleza y auditoría

Se empleó únicamente ZTF-NEWg [1], con 13,000 positivos y 30,000 negativos en dos archivos FITS. Cada registro contiene tres recortes de 63×63 y metadatos de origen. En el esquema observado, TDIM=(3,63,63) se interpreta como (63,63,3) en orden NumPy y se mueve explícitamente el último eje a la primera posición. Science, reference y difference siguen el orden descrito en [1]; las imágenes son compatibles visualmente con esa interpretación.

La auditoría recorrió 512,001,000 píxeles: no encontró NaN, infinitos, canales constantes ni tripletes exactamente duplicados. Los campos textuales se limpiaron de relleno nulo. Los 13,000 identificadores positivos son distintos; los negativos comparten el texto «no», por lo que no se usó como identidad. Se hallaron seis pares con coordenadas exactamente repetidas y 4,733 pares a distancia angular ≤91 segundos de arco. Repetir coordenadas no implica repetir imágenes.

### 2.2. Partición y prevención de fuga

Se construyeron componentes conexas uniendo registros que comparten campo+CCD+cuadrante a cualquier fecha, identificador de objeto no vacío, hash exacto o proximidad espacial ≤91 segundos de arco. El radio supera la diagonal de un recorte de 63×63 con escala de 1.012 segundos de arco/píxel [1]. Se obtuvieron 10,625 grupos; el mayor contiene 547 ejemplos. Los grupos completos se asignaron a una única partición. Se eligió una distribución cercana a 70/15/15 usando solo tamaños y etiquetas, con semilla 42.

| Partición | Bogus (0) | Real (1) | Total |
| --- | --- | --- | --- |
| Entrenamiento | 21,163 | 9,125 | 30,288 |
| Validación | 4,539 | 1,934 | 6,473 |
| Prueba | 4,298 | 1,941 | 6,239 |

El manifiesto CSV conserva ruta, fila, etiqueta, origen, coordenadas, grupo y partición; su SHA-256 se verifica al cargarlo. Esta estrategia reduce asociaciones observables entre conjuntos. No demuestra independencia absoluta de referencias sin WCS ni elimina el sesgo entre campos y épocas de ambas clases.

### 2.3. Normalización y aumento

Por canal y ejemplo se estima una escala robusta s=1.4826·MAD, usando desviación estándar si MAD es casi cero y un mínimo de 10⁻⁶. Science/reference se centran por su mediana; difference conserva el cero físico. Se aplica asinh al valor estandarizado, limitado a [-100,100]. No se ajustan estadísticas con test. El aumento usa flips horizontal y vertical independientes con probabilidad 0.5, sincronizados entre canales. No se usan recortes, colores RGB ni rotaciones arbitrarias. La posible alteración de patrones orientados del detector queda como limitación pendiente de ablación.

## 3. Arquitectura y entrenamiento

![Figura 1. ViT compacto implementado desde cero. Las dimensiones omiten el batch.](documentacion/figuras/arquitectura.png)

Figura 1. ViT compacto implementado desde cero. Las dimensiones omiten el batch.

### 3.1. Vision Transformer

Una proyección Conv2d con kernel=stride=7 convierte cada parche de 7×7×3 en un vector de dimensión 96. Los 81 parches cubren el recorte completo sin interpolación ni pérdida de bordes. Se agregan un token CLS y posiciones aprendidas, formando 82 tokens. Cuatro bloques pre-LayerNorm aplican atención de cuatro cabezas, conexiones residuales y un MLP 96→288→96 con GELU. Finalmente, LayerNorm y una capa lineal sobre CLS producen un logit. Dropout=0.1. El modelo tiene 395,713 parámetros y no usa pesos preentrenados.

La atención sigue A(Q,K,V)=softmax(QKᵀ/√d)V, con d=24 por cabeza. La similitud entre consultas y claves define cuánto contribuye cada valor a un token. Las conexiones residuales conservan una ruta para la información y los gradientes. El token CLS aprende una representación útil para la clasificación. Esta adaptación compacta deriva del principio ViT [2]; sus tamaños son decisiones del proyecto.

### 3.2. Pérdida y optimización

Se utiliza BCEWithLogits ponderada: L=−media[w·y·log(sigmoid(z))+(1−y)·log(1−sigmoid(z))], con w=21,163/9,125=2.3192. El peso procede solo de entrenamiento y aumenta el costo de perder positivos. La implementación opera con logits por estabilidad numérica. No se combina con oversampling ni Focal Loss. La puntuación sigmoid no se interpreta como probabilidad astronómica calibrada.

AdamW [3] usa lr=3×10⁻⁴, weight decay=0.01, batch=128, tres épocas de warmup y descenso coseno hasta 5% de la tasa inicial. Se aplica clipping de gradiente a 1.0 y precisión mixta CUDA. Se fijó un máximo de 30 épocas y paciencia de siete épocas sin mejora de AP mayor de 10⁻⁵. Se eligió el checkpoint de época 23 únicamente por AP de validación. No se compararon optimizadores ni se afirma optimalidad de estos hiperparámetros.

### 3.3. Ingeniería y verificación

Se reutilizó el entorno virtual local con PyTorch 2.5.1+cu121 y RTX 4050 de 6 GB. La caché float16 y la lectura por memoria mapeada evitan cargar todo el dataset en RAM. Las seis pruebas iniciales comprobaron ejes contra bytes big-endian, signo de difference, agrupamiento transitivo, ausencia de fuga, igualdad del preprocesamiento y backward real en GPU. Astropy no estuvo disponible por restricciones de red: se implementó un lector estricto del esquema observado, contrastado con el estándar FITS [5]; queda pendiente su comparación con Astropy.

## 4. Resultados cuantitativos

![Figura 2. Entrenamiento y validación. Línea vertical: checkpoint elegido (época 23). El eje AP muestra detalle desde 0.97; la primera AP de entrenamiento fue 0.8857.](documentacion/figuras/curvas_horizontal.png)

Figura 2. Entrenamiento y validación. Línea vertical: checkpoint elegido (época 23). El eje AP muestra detalle desde 0.97; la primera AP de entrenamiento fue 0.8857.

Se completaron 30 épocas, con 139.3 s acumulados en las etapas medidas de entrenamiento/validación, sin incluir auditoría, preparación ni generación de figuras. Después de la primera época, cada época tardó aproximadamente 4.4 s. Son mediciones locales de este modelo compacto y no estimaciones para ViT grandes. La separación de pérdidas al final sugiere ajuste creciente al entrenamiento, aun cuando AP de validación permaneció alta. No se afirma que el sobreajuste se haya eliminado.

| Métrica de prueba | ViT | Residual central 7×7 |
| --- | --- | --- |
| Average Precision | 99.73% | 89.13% |
| Precision | 99.17% | 83.23% |
| Recall | 98.45% | 91.29% |
| F1 | 98.81% | 87.08% |
| Accuracy | 99.26% | 91.57% |
| MCC | 0.9828 | 0.8103 |

El umbral ViT de 0.907804 maximiza F1 de validación y se congeló antes de evaluar 6,239 ejemplos de prueba. La matriz fue TN=4,282, FP=16, FN=30 y TP=1,911. Predecir siempre bogus daría accuracy de 68.89%; la prevalencia positiva de prueba fue 31.11%. La regla central usa el promedio firmado de difference normalizado en una apertura 7×7 y su propio umbral elegido en validación; se definió antes de examinar prueba.

AP se calcula como suma de precision ponderada por incrementos de recall [4], sin integración trapezoidal. Con 300 remuestras por grupos, el intervalo percentil del 95% fue AP=[0.9953,0.9987] y F1=[0.9840,0.9912]. Estos intervalos condicionan al modelo entrenado y al umbral fijo; no cubren variación entre semillas ni sesgo de dominio. La mejora frente a la regla central no demuestra superioridad frente a CNN ni causalidad de los patrones aprendidos.

## 4.1. Resultados cualitativos

![Figura 3. Cuatro aciertos de prueba, dos por clase, seleccionados al azar con semilla 42 entre los aciertos. Cada candidato muestra science, reference y difference. y=etiqueta del dataset; pred=clasificación; s=puntuación sigmoid.](documentacion/figuras/aciertos_horizontal.png)

Figura 3. Cuatro aciertos de prueba, dos por clase, seleccionados al azar con semilla 42 entre los aciertos. Cada candidato muestra science, reference y difference. y=etiqueta del dataset; pred=clasificación; s=puntuación sigmoid.

Los aciertos ilustran el uso conjunto de la observación reciente, el fondo de referencia y los residuales. La normalización facilita visualizar estructuras con distintas escalas de intensidad y conserva los residuales positivos y negativos de difference. Las imágenes aquí mostradas corresponden a entradas preprocesadas, no a reconstrucciones generadas ni a resultados de segmentación.

El criterio de selección de ejemplos se guardó junto con las predicciones. Mostrar aciertos únicamente no permite estimar sensibilidad, precisión ni utilidad científica; esas cantidades se calculan sobre todos los ejemplos de prueba y se acompañan con errores. Una puntuación cercana a uno describe la salida del clasificador bajo su pérdida y sus datos, no la certeza física de una supernova.

### 4.2. Alcance de la demostración

La inferencia recibe un registro de los FITS originales o un triplete NPY crudo de tres canales. Ejecuta el mismo preprocesamiento y cuantización que el entrenamiento, carga el checkpoint fijado y devuelve figura, etiqueta, puntuación y umbral en JSON. La demostración valida la clasificación de un candidato recortado. Recibir una fotografía completa exigiría un módulo adicional de generación/localización de candidatos, que no forma parte del proyecto.

## 5. Discusión, fallos y conclusiones

![Figura 4. FP (ID 18434) y FN (ID 36215) de mayor confianza por tipo. La selección de fallos no se usó para reajustar el modelo. Los scores se redondean para visualización.](documentacion/figuras/fallos_horizontal.png)

Figura 4. FP (ID 18434) y FN (ID 36215) de mayor confianza por tipo. La selección de fallos no se usó para reajustar el modelo. Los scores se redondean para visualización.

En el FP se aprecia un residual central positivo compacto, compatible visualmente con un transitorio. Una hipótesis es confusión morfológica; otra es una etiqueta negativa ruidosa. En el FN se aprecia una estructura residual compleja con componente negativa central y señal positiva próxima. Podría confundirse con defectos de sustracción. No se dispone de validación astronómica independiente para decidir estas causas; se presentan como hipótesis, no como explicaciones demostradas.

Los negativos se obtuvieron en campos 774–780 el 2 de enero de 2021, mientras que los positivos abarcan otras regiones y épocas [1]. El modelo podría aprovechar diferencias de adquisición incluso sin recibir metadatos. Agrupar tiles y vecinos reduce fuga observable, pero no elimina la asociación entre clase y procedencia. Los positivos se restringen a supernovas registradas y algunos negativos pueden ser reales. No se evaluaron otras bandas, telescopios ni un flujo prospectivo de alertas.

### 5.1. Conclusiones

El pipeline implementado permite auditar, entrenar, evaluar e inferir de manera reproducible con un ViT compacto. En esta partición obtuvo F1=0.9881, con 16 FP y 30 FN, y mejoró frente a una regla de residual central. El resultado respalda una capacidad de discriminación interna, no una confirmación astronómica ni una validación de despliegue. Quedan pendientes repeticiones con otras semillas, ablaciones de canales y aumentos, calibración y una evaluación externa con clases recogidas bajo condiciones comparables.

### Referencias

[1] Liu, Y. et al. (2025). Classification of real and bogus transients using active learning and semi-supervised learning. A&A, 693, A105. doi:10.1051/0004-6361/202348581. Datos y código: github.com/cherry0116/RB-C1000.

[2] Dosovitskiy, A. et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR. arXiv:2010.11929.

[3] Loshchilov, I. y Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR. arXiv:1711.05101.

[4] Scikit-learn. average_precision_score, documentación oficial. scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html.

[5] IAU FITS Working Group (2018). Definition of the Flexible Image Transport System, versión 4.0, §7.3. fits.gsfc.nasa.gov/standard40/fits_standard40aa-le.pdf.
