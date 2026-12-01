"""Genera notebook, figuras y textos desde los resultados reales ya congelados."""
import hashlib
import importlib.metadata as metadata
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ztf.train import load_manifest


def main():
    docs = ROOT/'documentacion'
    figures = docs/'figuras'
    figures.mkdir(parents=True, exist_ok=True)
    run = ROOT/'experimentos/vit_base_seed42'
    result = json.loads((run/'evaluacion/metrics.json').read_text(encoding='utf-8'))
    history = pd.read_csv(run/'history.csv')
    predictions = pd.read_csv(run/'evaluacion/test_predictions.csv')
    audit = json.loads((ROOT/'auditoria/resumen.json').read_text(encoding='utf-8'))
    frame = load_manifest(ROOT)
    cache = np.load(ROOT/'datos_preparados/images.npy', mmap_mode='r')
    p = lambda value: f'{value*100:.2f}%'
    # Figuras para proyección: texto más grande y proporción horizontal.
    plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
    def panel_triplets(rows, path, columns=2):
        rows = list(rows.itertuples())
        nr = (len(rows)+columns-1)//columns
        fig, axes = plt.subplots(nr, columns*3, figsize=(13.3, 2.65*nr), squeeze=False)
        for ax in axes.flat:
            ax.axis('off')
        for k, row in enumerate(rows):
            r, col = divmod(k, columns)
            x = cache[int(row.sample_id)]
            for ch, title in enumerate(('Science', 'Reference', 'Difference')):
                ax = axes[r, col*3+ch]
                a = x[ch].astype('f4')
                v = max(float(np.percentile(np.abs(a), 99.5)), .01)
                ax.imshow(a, cmap='gray' if ch < 2 else 'RdBu_r', vmin=-v, vmax=v, origin='lower')
                ax.set_title(title, fontsize=12)
                if ch == 1:
                    caption = f'ID {row.sample_id} | y={row.label}'
                    if hasattr(row, 'prediction'):
                        caption += f', pred={row.prediction} | s={row.score:.3f}'
                    ax.text(.5, -.08, caption,
                            transform=ax.transAxes, ha='center', va='top', fontsize=11)
        fig.tight_layout(w_pad=.7, h_pad=2)
        fig.savefig(path, dpi=180, bbox_inches='tight')
        plt.close(fig)
    correct = predictions[predictions.correct]
    correct4 = pd.concat([correct[correct.label == c].sample(2, random_state=42) for c in (0, 1)])
    panel_triplets(correct4, figures/'aciertos_horizontal.png')
    wrong = predictions[~predictions.correct].copy()
    wrong['confidence'] = np.where(wrong.label == 0, wrong.score, 1-wrong.score)
    wrong = wrong.sort_values('confidence', ascending=False)
    failures = pd.concat([wrong[wrong.label == c].head(1) for c in (0, 1)])
    panel_triplets(failures, figures/'fallos_horizontal.png')
    sample = pd.concat([frame[(frame.split == 'train') & (frame.label == c)].head(1) for c in (0, 1)])
    panel_triplets(sample, figures/'datos_horizontal.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    for ax, key, title in zip(axes, ('loss', 'ap'), ('BCE ponderada', 'Average Precision')):
        ax.plot(history.epoch, history[f'train_{key}'], color='#176b98', label='Entrenamiento')
        ax.plot(history.epoch, history[f'val_{key}'], color='#d0782b', label='Validación')
        ax.axvline(23, color='#999999', lw=1, ls='--')
        ax.set(xlabel='Época', title=title)
        ax.grid(alpha=.2)
    axes[0].legend(loc='upper right')
    axes[1].set_ylim(.97, 1.001)
    axes[1].text(1, .971, 'AP entrenamiento, época 1: 0.8857', fontsize=9)
    fig.tight_layout()
    fig.savefig(figures/'curvas_horizontal.png', dpi=180)
    plt.close(fig)
    # Diagrama exacto, generado por coordenadas y texto (no por ImageGen).
    fig, ax = plt.subplots(figsize=(12, 4.1))
    ax.set(xlim=(0, 12), ylim=(0, 4.1))
    ax.axis('off')
    boxes = [(0.1, 2.3, 2.1, 1.2, 'Triplete científico\n3 × 63 × 63'),
             (2.7, 2.3, 2.5, 1.2, '81 parches 7×7×3\nproyección → 96'),
             (5.7, 2.3, 2.5, 1.2, 'CLS + posición\n82 tokens × 96'),
             (8.7, 2.3, 3.1, 1.2, '4 bloques Transformer\n4 cabezas; MLP ×3')]
    for x, y, w, h, label in boxes:
        ax.add_patch(Rectangle((x, y), w, h, facecolor='#edf4f8', edgecolor='#176b98', lw=1.5))
        ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=13)
    for a, b in zip(boxes[:-1], boxes[1:]):
        ax.add_patch(FancyArrowPatch((a[0]+a[2], 2.9), (b[0], 2.9), arrowstyle='-|>', mutation_scale=12, color='#176b98'))
    ax.add_patch(Rectangle((.1, .35), 8.1, 1.2, facecolor='#fafafa', edgecolor='#a9b3bb'))
    ax.text(4.15, .95, 'Cada bloque: LN → atención → residual\nLN → MLP (GELU) → residual', ha='center', va='center', fontsize=14)
    ax.add_patch(Rectangle((8.7, .35), 3.1, 1.2, facecolor='#fff4e8', edgecolor='#d0782b', lw=1.5))
    ax.text(10.25, .95, 'LN del CLS → logit\nsigmoid → puntuación', ha='center', va='center', fontsize=13)
    ax.add_patch(FancyArrowPatch((10.25, 2.3), (10.25, 1.55), arrowstyle='-|>', mutation_scale=12, color='#176b98'))
    fig.tight_layout(pad=.1)
    fig.savefig(figures/'arquitectura.png', dpi=200)
    fig.savefig(figures/'arquitectura.svg')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    x = np.linspace(-50, 50, 501)
    ax.plot(x, np.arcsinh(x), color='#176b98')
    ax.axhline(0, color='#aaa', lw=.7)
    ax.axvline(0, color='#aaa', lw=.7)
    ax.set(xlabel='Residual / escala robusta', ylabel='asinh(residual / escala)', title='Difference conserva cero y signo')
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(figures/'normalizacion.png', dpi=180)
    plt.close(fig)

    # Versiones mínimas reales del entorno de entrenamiento.
    names = ['torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'nbformat', 'nbclient', 'ipykernel']
    locked = ['# Python 3.12; entorno usado realmente para este proyecto.', '--extra-index-url https://download.pytorch.org/whl/cu121']
    locked += [f'{name}=={metadata.version(name)}' for name in names]
    (ROOT/'requirements.lock.txt').write_text('\n'.join(locked)+'\n', encoding='utf-8')
    status_path = run/'training_complete.json'
    status = json.loads(status_path.read_text())
    status['test_evaluated'] = True
    status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')

    sections = []
    def page(title, blocks):
        sections.append({'title': title, 'blocks': blocks})
    def para(value): return {'type': 'p', 'text': value}
    def heading(value): return {'type': 'h2', 'text': value}
    def image(value, caption, height): return {'type': 'image', 'path': value, 'caption': caption, 'max_height': height}
    def table(values): return {'type': 'table', 'values': values}
    page('Clasificación visual de candidatos de supernova y detecciones espurias en ZTF mediante un Vision Transformer compacto', [
        para('Sergio Bernardo Robles Delgado | Proyecto final de Visión Computacional | 16 de noviembre de 2026'),
        heading('Abstract'),
        para(f'We evaluate a compact Vision Transformer trained from scratch to classify astronomical candidate cutouts in ZTF-NEWg. Each example contains science, reference and difference images. The 43,000 triplets were audited and split by connected groups combining detector tiles, object identifiers, exact image hashes and spatial proximity. The test set contains 6,239 candidates. Validation alone selected the checkpoint and decision threshold. Test average precision was {result["average_precision"]:.4f} and F1 was {result["f1"]:.4f}. A central-residual heuristic achieved F1={result["baselines"]["central_residual"]["f1"]:.4f}. These results support internal classification performance, but acquisition biases and uncertain negative labels prevent extrapolation to a general astronomical alert stream.'),
        heading('Resumen'),
        para(f'Se implementó un ViT compacto para clasificar tripletes astronómicos de banda g como candidatos reales del conjunto o detecciones espurias. La auditoría cubrió todos los píxeles de 43,000 registros. Se generaron particiones por grupos relacionados, se conservó el signo del canal de diferencia y se evaluó un modelo de 395,713 parámetros. En prueba se obtuvo F1 de {p(result["f1"])} y recall de {p(result["recall"])}. Se documentan aciertos, errores y límites de las etiquetas. El sistema prioriza recortes para revisión; no confirma supernovas ni localiza objetos en campos completos.'),
        heading('1. Introducción'),
        para('La observación repetida del cielo produce candidatos cuya variación de brillo puede requerir seguimiento. La inspección manual de cada detección limita la rapidez de selección. Diferencias de imágenes, defectos de sustracción y variaciones del fondo también generan candidatos espurios [1]. La tarea estudiada consiste en asignar una puntuación visual a un candidato previamente recortado, utilizando su observación reciente, su referencia y la imagen de diferencia suministrada.'),
        para('Se eligió ViT [2] porque permite aprender relaciones entre parches de los tres canales mediante atención. Esta capacidad constituye una motivación arquitectónica, no una prueba de superioridad frente a redes convolucionales. El alcance experimental es entrenar y evaluar un ViT supervisado compacto con datos de un conjunto nuevo respecto de las prácticas del curso. No se reproduce la estrategia activa y semisupervisada de RB-C1000 ni se comparan directamente sus métricas publicadas con las obtenidas aquí.')])
    page('2. Datos y preparación', [
        heading('2.1. Naturaleza y auditoría'),
        para('Se empleó únicamente ZTF-NEWg [1], con 13,000 positivos y 30,000 negativos en dos archivos FITS. Cada registro contiene tres recortes de 63×63 y metadatos de origen. En el esquema observado, TDIM=(3,63,63) se interpreta como (63,63,3) en orden NumPy y se mueve explícitamente el último eje a la primera posición. Science, reference y difference siguen el orden descrito en [1]; las imágenes son compatibles visualmente con esa interpretación.'),
        para('La auditoría recorrió 512,001,000 píxeles: no encontró NaN, infinitos, canales constantes ni tripletes exactamente duplicados. Los campos textuales se limpiaron de relleno nulo. Los 13,000 identificadores positivos son distintos; los negativos comparten el texto «no», por lo que no se usó como identidad. Se hallaron seis pares con coordenadas exactamente repetidas y 4,733 pares a distancia angular ≤91 segundos de arco. Repetir coordenadas no implica repetir imágenes.'),
        heading('2.2. Partición y prevención de fuga'),
        para('Se construyeron componentes conexas uniendo registros que comparten campo+CCD+cuadrante a cualquier fecha, identificador de objeto no vacío, hash exacto o proximidad espacial ≤91 segundos de arco. El radio supera la diagonal de un recorte de 63×63 con escala de 1.012 segundos de arco/píxel [1]. Se obtuvieron 10,625 grupos; el mayor contiene 547 ejemplos. Los grupos completos se asignaron a una única partición. Se eligió una distribución cercana a 70/15/15 usando solo tamaños y etiquetas, con semilla 42.'),
        table([['Partición', 'Bogus (0)', 'Real (1)', 'Total'], ['Entrenamiento', '21,163', '9,125', '30,288'], ['Validación', '4,539', '1,934', '6,473'], ['Prueba', '4,298', '1,941', '6,239']]),
        para('El manifiesto CSV conserva ruta, fila, etiqueta, origen, coordenadas, grupo y partición; su SHA-256 se verifica al cargarlo. Esta estrategia reduce asociaciones observables entre conjuntos. No demuestra independencia absoluta de referencias sin WCS ni elimina el sesgo entre campos y épocas de ambas clases.'),
        heading('2.3. Normalización y aumento'),
        para('Por canal y ejemplo se estima una escala robusta s=1.4826·MAD, usando desviación estándar si MAD es casi cero y un mínimo de 10⁻⁶. Science/reference se centran por su mediana; difference conserva el cero físico. Se aplica asinh al valor estandarizado, limitado a [-100,100]. No se ajustan estadísticas con test. El aumento usa flips horizontal y vertical independientes con probabilidad 0.5, sincronizados entre canales. No se usan recortes, colores RGB ni rotaciones arbitrarias. La posible alteración de patrones orientados del detector queda como limitación pendiente de ablación.')])
    page('3. Arquitectura y entrenamiento', [
        image('figuras/arquitectura.png', 'Figura 1. ViT compacto implementado desde cero. Las dimensiones omiten el batch.', 175),
        heading('3.1. Vision Transformer'),
        para('Una proyección Conv2d con kernel=stride=7 convierte cada parche de 7×7×3 en un vector de dimensión 96. Los 81 parches cubren el recorte completo sin interpolación ni pérdida de bordes. Se agregan un token CLS y posiciones aprendidas, formando 82 tokens. Cuatro bloques pre-LayerNorm aplican atención de cuatro cabezas, conexiones residuales y un MLP 96→288→96 con GELU. Finalmente, LayerNorm y una capa lineal sobre CLS producen un logit. Dropout=0.1. El modelo tiene 395,713 parámetros y no usa pesos preentrenados.'),
        para('La atención sigue A(Q,K,V)=softmax(QKᵀ/√d)V, con d=24 por cabeza. La similitud entre consultas y claves define cuánto contribuye cada valor a un token. Las conexiones residuales conservan una ruta para la información y los gradientes. El token CLS aprende una representación útil para la clasificación. Esta adaptación compacta deriva del principio ViT [2]; sus tamaños son decisiones del proyecto.'),
        heading('3.2. Pérdida y optimización'),
        para('Se utiliza BCEWithLogits ponderada: L=−media[w·y·log(sigmoid(z))+(1−y)·log(1−sigmoid(z))], con w=21,163/9,125=2.3192. El peso procede solo de entrenamiento y aumenta el costo de perder positivos. La implementación opera con logits por estabilidad numérica. No se combina con oversampling ni Focal Loss. La puntuación sigmoid no se interpreta como probabilidad astronómica calibrada.'),
        para('AdamW [3] usa lr=3×10⁻⁴, weight decay=0.01, batch=128, tres épocas de warmup y descenso coseno hasta 5% de la tasa inicial. Se aplica clipping de gradiente a 1.0 y precisión mixta CUDA. Se fijó un máximo de 30 épocas y paciencia de siete épocas sin mejora de AP mayor de 10⁻⁵. Se eligió el checkpoint de época 23 únicamente por AP de validación. No se compararon optimizadores ni se afirma optimalidad de estos hiperparámetros.'),
        heading('3.3. Ingeniería y verificación'),
        para('Se reutilizó el entorno virtual local con PyTorch 2.5.1+cu121 y RTX 4050 de 6 GB. La caché float16 y la lectura por memoria mapeada evitan cargar todo el dataset en RAM. Las seis pruebas iniciales comprobaron ejes contra bytes big-endian, signo de difference, agrupamiento transitivo, ausencia de fuga, igualdad del preprocesamiento y backward real en GPU. Astropy no estuvo disponible por restricciones de red: se implementó un lector estricto del esquema observado, contrastado con el estándar FITS [5]; queda pendiente su comparación con Astropy.')])
    page('4. Resultados cuantitativos', [
        image('figuras/curvas_horizontal.png', 'Figura 2. Entrenamiento y validación. Línea vertical: checkpoint elegido (época 23). El eje AP muestra detalle desde 0.97; la primera AP de entrenamiento fue 0.8857.', 165),
        para('Se completaron 30 épocas, con 139.3 s acumulados en las etapas medidas de entrenamiento/validación, sin incluir auditoría, preparación ni generación de figuras. Después de la primera época, cada época tardó aproximadamente 4.4 s. Son mediciones locales de este modelo compacto y no estimaciones para ViT grandes. La separación de pérdidas al final sugiere ajuste creciente al entrenamiento, aun cuando AP de validación permaneció alta. No se afirma que el sobreajuste se haya eliminado.'),
        table([['Métrica de prueba', 'ViT', 'Residual central 7×7'], ['Average Precision', p(result['average_precision']), p(result['baselines']['central_residual']['average_precision'])], ['Precision', p(result['precision']), p(result['baselines']['central_residual']['precision'])], ['Recall', p(result['recall']), p(result['baselines']['central_residual']['recall'])], ['F1', p(result['f1']), p(result['baselines']['central_residual']['f1'])], ['Accuracy', p(result['accuracy']), p(result['baselines']['central_residual']['accuracy'])], ['MCC', f'{result["mcc"]:.4f}', f'{result["baselines"]["central_residual"]["mcc"]:.4f}']]),
        para(f'El umbral ViT de {result["selection"]["threshold"]:.6f} maximiza F1 de validación y se congeló antes de evaluar 6,239 ejemplos de prueba. La matriz fue TN=4,282, FP=16, FN=30 y TP=1,911. Predecir siempre bogus daría accuracy de 68.89%; la prevalencia positiva de prueba fue 31.11%. La regla central usa el promedio firmado de difference normalizado en una apertura 7×7 y su propio umbral elegido en validación; se definió antes de examinar prueba.'),
        para('AP se calcula como suma de precision ponderada por incrementos de recall [4], sin integración trapezoidal. Con 300 remuestras por grupos, el intervalo percentil del 95% fue AP=[0.9953,0.9987] y F1=[0.9840,0.9912]. Estos intervalos condicionan al modelo entrenado y al umbral fijo; no cubren variación entre semillas ni sesgo de dominio. La mejora frente a la regla central no demuestra superioridad frente a CNN ni causalidad de los patrones aprendidos.')])
    page('4.1. Resultados cualitativos', [
        image('figuras/aciertos_horizontal.png', 'Figura 3. Cuatro aciertos de prueba, dos por clase, seleccionados al azar con semilla 42 entre los aciertos. Cada candidato muestra science, reference y difference. y=etiqueta del dataset; pred=clasificación; s=puntuación sigmoid.', 290),
        para('Los aciertos ilustran el uso conjunto de la observación reciente, el fondo de referencia y los residuales. La normalización facilita visualizar estructuras con distintas escalas de intensidad y conserva los residuales positivos y negativos de difference. Las imágenes aquí mostradas corresponden a entradas preprocesadas, no a reconstrucciones generadas ni a resultados de segmentación.'),
        para('El criterio de selección de ejemplos se guardó junto con las predicciones. Mostrar aciertos únicamente no permite estimar sensibilidad, precisión ni utilidad científica; esas cantidades se calculan sobre todos los ejemplos de prueba y se acompañan con errores. Una puntuación cercana a uno describe la salida del clasificador bajo su pérdida y sus datos, no la certeza física de una supernova.'),
        heading('4.2. Alcance de la demostración'),
        para('La inferencia recibe un registro de los FITS originales o un triplete NPY crudo de tres canales. Ejecuta el mismo preprocesamiento y cuantización que el entrenamiento, carga el checkpoint fijado y devuelve figura, etiqueta, puntuación y umbral en JSON. La demostración valida la clasificación de un candidato recortado. Recibir una fotografía completa exigiría un módulo adicional de generación/localización de candidatos, que no forma parte del proyecto.')])
    page('5. Discusión, fallos y conclusiones', [
        image('figuras/fallos_horizontal.png', 'Figura 4. FP (ID 18434) y FN (ID 36215) de mayor confianza por tipo. La selección de fallos no se usó para reajustar el modelo. Los scores se redondean para visualización.', 160),
        para('En el FP se aprecia un residual central positivo compacto, compatible visualmente con un transitorio. Una hipótesis es confusión morfológica; otra es una etiqueta negativa ruidosa. En el FN se aprecia una estructura residual compleja con componente negativa central y señal positiva próxima. Podría confundirse con defectos de sustracción. No se dispone de validación astronómica independiente para decidir estas causas; se presentan como hipótesis, no como explicaciones demostradas.'),
        para('Los negativos se obtuvieron en campos 774–780 el 2 de enero de 2021, mientras que los positivos abarcan otras regiones y épocas [1]. El modelo podría aprovechar diferencias de adquisición incluso sin recibir metadatos. Agrupar tiles y vecinos reduce fuga observable, pero no elimina la asociación entre clase y procedencia. Los positivos se restringen a supernovas registradas y algunos negativos pueden ser reales. No se evaluaron otras bandas, telescopios ni un flujo prospectivo de alertas.'),
        heading('5.1. Conclusiones'),
        para(f'El pipeline implementado permite auditar, entrenar, evaluar e inferir de manera reproducible con un ViT compacto. En esta partición obtuvo F1={result["f1"]:.4f}, con 16 FP y 30 FN, y mejoró frente a una regla de residual central. El resultado respalda una capacidad de discriminación interna, no una confirmación astronómica ni una validación de despliegue. Quedan pendientes repeticiones con otras semillas, ablaciones de canales y aumentos, calibración y una evaluación externa con clases recogidas bajo condiciones comparables.'),
        heading('Referencias'),
        para('[1] Liu, Y. et al. (2025). Classification of real and bogus transients using active learning and semi-supervised learning. A&A, 693, A105. doi:10.1051/0004-6361/202348581. Datos y código: github.com/cherry0116/RB-C1000.'),
        para('[2] Dosovitskiy, A. et al. (2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR. arXiv:2010.11929.'),
        para('[3] Loshchilov, I. y Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR. arXiv:1711.05101.'),
        para('[4] Scikit-learn. average_precision_score, documentación oficial. scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html.'),
        para('[5] IAU FITS Working Group (2018). Definition of the Flexible Image Transport System, versión 4.0, §7.3. fits.gsfc.nasa.gov/standard40/fits_standard40aa-le.pdf.')])
    (docs/'article_pages.json').write_text(json.dumps(sections, ensure_ascii=False, indent=2), encoding='utf-8')
    md = []
    for i, section in enumerate(sections):
        md.append(('# ' if i == 0 else '## ')+section['title'])
        for block in section['blocks']:
            if block['type'] == 'p': md.append(block['text'])
            elif block['type'] == 'h2': md.append('### '+block['text'])
            elif block['type'] == 'image': md.append(f'![{block["caption"]}]({block["path"]})\n\n'+block['caption'])
            else:
                vals = block['values']
                md.append('\n'.join(['| '+' | '.join(vals[0])+' |', '| '+' | '.join(['---']*len(vals[0]))+' |']+['| '+' | '.join(r)+' |' for r in vals[1:]]))
    (docs/'articulo.md').write_text('\n\n'.join(md)+'\n', encoding='utf-8')

    guide = '''# Guía para comprender y defender el proyecto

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
'''
    (docs/'guia_defensa.md').write_text(guide, encoding='utf-8')
    (docs/'cumplimiento.md').write_text('''# Trazabilidad de los lineamientos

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
''', encoding='utf-8')

    cells = []
    mdcell = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s))
    mdcell('# Proyecto final: ViT para tripletes astronómicos ZTF\n\n**Sergio Bernardo Robles Delgado**\n\nClasificación binaria visual, no detección de campo completo ni confirmación de supernovas. Este cuaderno explica y muestra el experimento real; el código modular vive en `ztf/`. Ejecutar todo reutiliza resultados y no reentrena ni reajusta con test.')
    code('from pathlib import Path\nimport sys, json\nimport numpy as np\nimport pandas as pd\nimport torch\nfrom IPython.display import display, Image, Markdown\nROOT = Path.cwd()\nif not (ROOT / "config.json").exists():\n    raise RuntimeError("Abre Jupyter desde la carpeta proyecto final")\nsys.path.insert(0, str(ROOT))\nRUN = ROOT / "experimentos/vit_base_seed42"\nprint("Python:", sys.executable)\nprint("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")')
    mdcell('## 1. Datos e independencia\n\n43,000 tripletes: 30,000 bogus (`0`) y 13,000 reales del conjunto (`1`). Se agruparon tiles del detector, objetos, imágenes exactas y vecinos a ≤91″ antes de separar train/val/test. La procedencia de las clases permanece sesgada por fechas y campos.')
    code('from ztf.train import load_manifest\nmanifest = load_manifest(ROOT)\ndisplay(pd.crosstab(manifest["split"], manifest["label"]))\naudit = json.loads((ROOT / "auditoria/resumen.json").read_text(encoding="utf-8"))\nprint("Grupos:", audit["groups"], "Pares vecinos:", audit["nearby_pairs_within_91_arcsec"])\nprint("No finitos:", sum(s["nonfinite_pixels"] for s in audit["sources"]))\ndisplay(Image(filename=str(ROOT / "auditoria/tripletes.png"), width=650))')
    mdcell('## 2. Preprocesamiento común\n\nLos canales son science/reference/difference. FITS `(3,63,63)` en TDIM corresponde a NumPy `(63,63,3)`; se convierte explícitamente a CHW. Para science/reference se resta mediana; difference conserva su cero. La escala es $1.4826\\,MAD$ con fallback a desviación estándar. Se usa $\\operatorname{asinh}(\\operatorname{clip}(z,-100,100))$. Los flips son comunes a los tres canales.')
    code('from ztf.fits import ZTFTable\nfrom ztf.data import preprocess\nrecord = manifest[manifest.label == 1].iloc[0]\nraw = ZTFTable(ROOT / record.source).images(int(record.row))\nx = preprocess(raw)\nprint("CHW:", raw.shape, "Preprocesado:", x.shape, "Finito:", np.isfinite(x).all())\nprint("Signo difference conservado:", np.array_equal(np.sign(x[2]), np.sign(raw[2])))')
    mdcell('## 3. Arquitectura desde cero\n\n$63/7=9$: 81 parches de 147 valores proyectados a 96. CLS + posiciones aprendidas forman 82 tokens. Cuatro bloques pre-LN, cuatro cabezas, MLP ×3 y dropout 0.1.\n\n$\\mathrm{Attention}(Q,K,V)=\\mathrm{softmax}(QK^T/\\sqrt{d_k})V$, con $d_k=24$. Consulta `Attention.forward`, `Block.forward` y `CompactViT.forward` en `ztf/model.py`.')
    code('from ztf.model import CompactViT\nconfig = json.loads((ROOT / "config.json").read_text())\nmodel = CompactViT(**config["model"])\nprint(model)\nprint("Parámetros:", sum(p.numel() for p in model.parameters()))\ndisplay(Image(filename=str(ROOT / "documentacion/figuras/arquitectura.png"), width=1000))')
    mdcell('## 4. Entrenamiento\n\nBCEWithLogits con peso positivo $21163/9125$. AdamW, lr=3e-4, batch 128, warmup/coseno, AMP y parada temprana por AP de validación. La tasa y los tamaños son elecciones empíricas. La puntuación no está calibrada. Para entrenar una variante, usa un nombre nuevo y decide los cambios antes de mirar su prueba.')
    code('display(config)\nENTRENAR_NUEVO = False\nif ENTRENAR_NUEVO:\n    from datetime import datetime\n    from ztf.train import train\n    nuevo_nombre = "vit_" + datetime.now().strftime("%Y%m%d_%H%M%S")\n    train(ROOT, nuevo_nombre)\nelse:\n    print("Se reutiliza el entrenamiento completo vit_base_seed42; no se reentrena.")')
    code('history = pd.read_csv(RUN / "history.csv")\ndisplay(history.tail())\ndisplay(Image(filename=str(RUN / "curvas.png"), width=1100))\nprint("La loss train sigue bajando más que val; no afirmamos ausencia de sobreajuste.")')
    mdcell('## 5. Evaluación congelada\n\nCheckpoint y umbral elegidos solo con validación. AP no usa un umbral; F1 sí. Se muestra prueba ya calculada, sin volver a elegir parámetros. El baseline usa la media firmada de la apertura central 7×7 de difference, con umbral de validación propio.')
    code('metrics = json.loads((RUN / "evaluacion/metrics.json").read_text(encoding="utf-8"))\nkeys = ["average_precision", "precision", "recall", "f1", "accuracy", "mcc", "roc_auc"]\ndisplay(pd.DataFrame({"ViT": {k:metrics[k] for k in keys}, "Residual central": {k:metrics["baselines"]["central_residual"][k] for k in keys}}))\nprint("Selección:", metrics["selection"])\nprint("Intervalos:", metrics["uncertainty"])\ndisplay(Image(filename=str(RUN / "evaluacion/metricas.png"), width=950))')
    mdcell('## 6. Aciertos y fallos\n\nLos aciertos se muestrean con semilla fija, dos por clase. Se muestran FP y FN de mayor confianza. Residuales compactos o estructuras de sustracción son hipótesis visuales de confusión. Algunas etiquetas negativas podrían ser ruidosas; hace falta revisión experta para comprobarlo.')
    code('display(Image(filename=str(ROOT / "documentacion/figuras/aciertos_horizontal.png"), width=1050))\ndisplay(Image(filename=str(ROOT / "documentacion/figuras/fallos_horizontal.png"), width=1050))\nfailures = pd.read_csv(RUN / "evaluacion/fallos.csv")\ndisplay(failures[["sample_id", "label", "prediction", "score", "information"]].head())')
    mdcell('## 7. Inferencia y reproducción\n\n`proyecto.py inferir --fits ARCHIVO --row FILA --output FIGURA.png` procesa un registro crudo. También acepta `--npy` para tripletes científicos sin preprocesar. La demo guardada proviene de la fila 0 de positivos. `Ver_Demo.cmd` crea una nueva predicción y la abre. `Entrenar.cmd` ejecuta un experimento nuevo.\n\nLos seis controles de integridad viven en `tests/test_pipeline.py`. El README documenta comandos, límites y fuentes.')
    code('display(json.loads((ROOT / "demo/candidato_real_0.json").read_text(encoding="utf-8")))\ndisplay(Image(filename=str(ROOT / "demo/candidato_real_0.png"), width=800))')
    mdcell('## 8. Conclusiones y pendientes\n\nF1=98.81% en esta prueba interna. Hubo 16 FP y 30 FN. No se demostró superioridad frente a CNN ni funcionamiento sobre alertas generales. Pendientes: contraste con Astropy, otras semillas, ablaciones, calibración, revisión experta y evaluación externa equilibrada.\n\n**Referencias:** Liu et al. (2025), DOI 10.1051/0004-6361/202348581; Dosovitskiy et al. (2021), arXiv:2010.11929; Loshchilov y Hutter (2019), arXiv:1711.05101. Ver bibliografía y guía de Q&A en `documentacion/`.')
    notebook = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python (tarea lara GPU)', 'language': 'python', 'name': 'tarea-lara-gpu'}, 'language_info': {'name': 'python', 'version': '3.12.13'}})
    nbf.validate(notebook)
    nbf.write(notebook, ROOT/'proyecto_final_ztf_vit.ipynb')
    summary = f'''# Estado del proyecto — 16 de noviembre de 2026

Implementación y primer experimento completos. Modelo elegido: época 23 de 30,
395,713 parámetros, umbral {result['selection']['threshold']:.6f} de validación.

| Métrica de prueba | Valor |
|---|---:|
| Average Precision | {p(result['average_precision'])} |
| Precision | {p(result['precision'])} |
| Recall | {p(result['recall'])} |
| F1 | {p(result['f1'])} |
| Accuracy | {p(result['accuracy'])} |
| FP / FN | 16 / 30 |

Prueba de 6,239 ejemplos separados por grupos. No es una validación externa.
El artículo y la presentación describen este experimento, sin resultados
inventados de ablaciones o métodos que no se ejecutaron.
'''
    (ROOT/'ESTADO_PROYECTO.md').write_text(summary, encoding='utf-8')
    print('Materiales generados. Notebook:', len(cells), 'celdas. Artículo:', len(sections), 'páginas previstas.')


if __name__ == '__main__':
    main()
