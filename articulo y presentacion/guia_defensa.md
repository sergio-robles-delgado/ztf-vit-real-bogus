# Guía para comprender y defender el proyecto

La defensa dura 10 minutos. La presentación tiene 10 diapositivas sin código.
Los tiempos de exposición son 50, 60, 60, 60, 75, 65, 75, 45, 65 y 45 segundos.

| Pregunta probable | Respuesta breve | Código para estudiar |
|---|---|---|
| ¿Qué resuelve? | Clasifica candidatos ya recortados para priorizar revisión astronómica. No confirma supernovas. | proyecto.py / ztf/infer.py |
| ¿Por qué esos datos? | Es un problema real con tripletes científicos, distinto de los datasets de clase. La etiqueta positiva está restringida a SNe de TNS. | ztf/prepare.py: prepare |
| ¿Por qué ViT? | Aprende relaciones entre parches de los tres canales. Se evalúa esa elección; no se demostró superioridad frente a CNN. | ztf/model.py: CompactViT |
| ¿Son canales RGB? | No: son ciencia, referencia y diferencia. El orden FITS se transforma explícitamente HWC→CHW. | ztf/fits.py: ZTFTable.images |
| ¿Por qué parche 7? | 63/7=9: produce 81 parches y no pierde bordes. Cada parche tiene 147 valores. | ztf/model.py: patch_embedding |
| ¿Por qué 96 y cuatro cabezas? | Modelo pequeño para 43,000 muestras y 6 GB; cada cabeza usa dimensión 24. Es una elección empírica. | ztf/model.py: Attention |
| ¿Qué aprende CLS? | Una representación global entrenada para predecir la etiqueta del ejemplo. | ztf/model.py: CompactViT.forward |
| ¿Qué hacen Q, K y V? | Q compara un token con K; softmax convierte similitudes en pesos sobre V. | ztf/model.py: Attention.forward |
| ¿Por qué LayerNorm y residuales? | Normalizan las representaciones y mantienen rutas para información y gradientes. | ztf/model.py: Block.forward |
| ¿Por qué BCEWithLogits? | Es clasificación binaria y permite una fórmula estable numéricamente con logits. | ztf/train.py: train |
| ¿Por qué peso 2.3192? | Hay 21,163 negativos y 9,125 positivos en train. Aumenta el costo de errores positivos. | ztf/train.py: counts, weight |
| ¿La puntuación es una probabilidad física? | No está calibrada; depende de la pérdida ponderada y de la selección del dataset. | ztf/infer.py: infer |
| ¿Por qué umbral 0.907804 y no 0.5? | Se eligió por F1 de validación después de entrenar. Se mantuvo fijo al abrir prueba. | ztf/evaluate.py: choose_threshold |
| ¿Cómo evitan fuga? | Componentes por tile/objeto/hash/proximidad; ninguna componente cruza particiones. | ztf/prepare.py: related_groups |
| ¿Por qué no dividir al azar por filas? | Objetos, referencias o recortes vecinos podrían quedar a ambos lados e inflar métricas. | tests/test_pipeline.py: test_all_split_constraints |
| ¿Qué diferencia AP y F1? | AP integra el orden de scores por incrementos de recall. F1 evalúa un umbral fijo. | ztf/evaluate.py: metrics |
| ¿Por qué no solo accuracy? | La regla siempre bogus ya logra 68.89%, pero pierde todos los positivos. | evaluacion/metrics.json |
| ¿Qué demuestra la referencia central? | ViT supera una regla sencilla (F1 98.81% frente a 87.08%) en este conjunto; no es una comparación con CNN. | ztf/evaluate.py: val_central |
| ¿Ya no hay sobreajuste? | No puede afirmarse. La loss train sigue bajando y val se separa; se seleccionó el checkpoint por validación. | history.csv y curvas.png |
| ¿Qué falló? | 16 FP y 30 FN. En los ejemplos hay residuales ambiguos; no conocemos la causa física definitiva. | evaluacion/fallos.csv |
| ¿Qué significan los intervalos? | Bootstrap de 300 remuestras por grupo, condicionado al modelo; no cubre incertidumbre de dominio o entre semillas. | ztf/evaluate.py: group_bootstrap |
| ¿Qué falta para uso real? | Datos externos con procedencias equilibradas, revisión experta, calibración y validación prospectiva. | README.md: límites |

## Qué sí se hizo

Auditoría completa, manifiestos, ViT desde cero, entrenamiento de 30 épocas,
selección por validación, test separado, inferencia desde FITS, curvas y casos.
No hubo mode collapse (no es una GAN), falta de VRAM ni fallos de convergencia.
Los retos observados fueron lectura FITS sin Astropy, metadatos con relleno,
agrupamiento para evitar fuga y normalización de imágenes firmadas.

## Qué no se debe afirmar

No se comprobó superioridad respecto a CNN/ResNet. No se reprodujo RB-C1000.
No se implementó aprendizaje activo ni semisupervisado. No se entrenó con solo
1,000 etiquetas. No se validó ZTF-NEWr/NEWm, otros telescopios o alertas generales.
No se probaron todavía otras semillas, Focal Loss, ablaciones o calibración.
Los mapas de atención no se generaron ni se presentan como explicación causal.

## Ruta de lectura del código

1. proyecto.py: comandos y rutas.
2. ztf/fits.py y ztf/data.py: forma de entrada y preprocesamiento.
3. ztf/model.py: seguir tensores (B,3,63,63) → (B,81,96) → (B,82,96) → (B,).
4. ztf/train.py: logits → loss → backward → optimizador; elegir best por val AP.
5. ztf/evaluate.py: umbral en validación antes de mirar prueba.
6. ztf/infer.py: comprobar que el despliegue repite transformaciones.

## Pendientes científicos, sin resultados inventados

Revisión externa y experta, contraste del lector con Astropy, repetición entre
semillas, ablaciones predefinidas y análisis de calibración. Cualquier elección
de hiperparámetros se hará con validación, conservando los resultados originales.
