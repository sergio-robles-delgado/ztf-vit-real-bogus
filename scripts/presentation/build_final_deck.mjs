import fs from 'node:fs/promises';
import { constants as fsConstants } from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const RUNTIME = process.env.ZTF_RUNTIME_DIR ?? 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1116-1220-0_26.1116.1220.0_x64__3k8sg7r9htsxt/dependencies';
const SKILL = process.env.ZTF_PRESENTATION_SKILL ?? 'C:/Users/sergi/.codex/plugins/cache/openai-primary-runtime/presentations/26.1116.12020/skills/presentations';
const RUNTIME_PYTHON = path.join(RUNTIME, 'python/python.exe');
process.env.RUNTIME_NODE_MODULES = path.join(RUNTIME, 'node/node_modules');
const requireRuntime = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, '__runtime__.cjs'));
const { FileBlob, Presentation, PresentationFile } = await import(pathToFileURL(requireRuntime.resolve('@oai/artifact-tool')).href);
const { finalizePresentation, applyPresentationChartFont, resolvePresentationFont } =
  await import(pathToFileURL(path.join(SKILL, 'container_tools/artifact_tool_utils.mjs')).href);

const revision = process.env.ZTF_PPT_REVISION ?? '01';
const EVIDENCE_DIR = path.join(ROOT, 'documentacion/presentacion_final');
const TMP = path.join(ROOT, 'tmp', 'presentacion_final_20261117', 'revision_' + revision);
const OUTPUT = path.join(EVIDENCE_DIR, 'publicado_' + revision);
await fs.mkdir(TMP, { recursive: true });
await fs.mkdir(OUTPUT, { recursive: true });
const evidence = JSON.parse(await fs.readFile(path.join(EVIDENCE_DIR, 'evidence.json'), 'utf8'));
const M = evidence.metrics;
const B = M.baselines.central_residual;
const H = evidence.history;
const FONT = resolvePresentationFont({ fontFamily: 'Arial' });
const C = { navy: '#16384D', blue: '#16688A', orange: '#B45C1F', gray: '#51636E',
  pale: '#F0F5F7', grid: '#CAD6DD', white: '#FFFFFF' };
const pres = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const narration = [];
const pct = v => (v * 100).toFixed(2) + '%';
const hash = b => createHash('sha256').update(b).digest('hex');

function text(slide, value, x, y, w, h, size = 28, color = C.navy, bold = false, align = 'left') {
  const box = slide.shapes.add({
    geometry: 'textbox', name: value.slice(0, 65),
    position: { left: x, top: y, width: w, height: h },
    fill: 'none', line: { fill: 'none', width: 0 },
  });
  box.text = value;
  box.text.style = { typeface: FONT, fontSize: size, color, bold,
    autoFit: 'none', wrap: 'square', insets: 0, verticalAlignment: 'top', alignment: align };
  return box;
}

function addSlide(title, seconds, talk, sources, cover = false) {
  const slide = pres.slides.add();
  slide.background.fill = C.white;
  if (!cover) text(slide, title, 56, 42, 1168, 62, 44, C.navy, true);
  const n = pres.slides.items.length;
  text(slide, String(n).padStart(2, '0'), 1172, 677, 52, 25, 18, C.gray, false, 'right');
  slide.speakerNotes.text = 'Tiempo sugerido: ' + seconds + ' segundos.\n\n' + talk +
    '\n\nFuentes y evidencia:\n' + sources;
  narration.push({ slide: n, title, seconds, talk, sources });
  return slide;
}

function table(slide, values, x, y, w, h, widths, size = 26) {
  const t = slide.tables.add({ rows: values.length, columns: values[0].length,
    left: x, top: y, width: w, height: h, columnWidths: widths, values });
  t.borders.assign({ fill: C.grid, width: 0.7, style: 'solid' });
  for (let r = 0; r < values.length; r++) for (let c = 0; c < values[r].length; c++) {
    const cell = t.getCell(r, c);
    cell.fill = r === 0 ? C.navy : C.white;
    cell.text.style = { typeface: FONT, fontSize: size, bold: r === 0,
      color: r === 0 ? C.white : C.navy };
  }
  return t;
}

async function image(slide, relative, x, y, w, h, alt) {
  const data = await fs.readFile(path.join(EVIDENCE_DIR, relative));
  slide.images.add({ blob: data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength),
    contentType: 'image/png', alt, fit: 'contain',
    position: { left: x, top: y, width: w, height: h } });
}

async function triplet(slide, record, x, y, size = 165, gap = 10, caption = true) {
  for (let ch = 0; ch < 3; ch++) {
    text(slide, ['Ciencia', 'Referencia', 'Diferencia'][ch],
      x + ch * (size + gap), y - 32, size, 28, 23, C.navy, false, 'center');
    await image(slide, record.images[ch], x + ch * (size + gap), y, size, size,
      'Registro ' + record.id + ', canal ' + ['science', 'reference', 'difference'][ch] +
      ', píxeles preprocesados originales');
  }
  if (caption) text(slide, 'ID ' + record.id + '   y=' + record.label + '   pred=' + record.prediction +
    '   s=' + record.score.toFixed(4), x, y + size + 8, 3 * size + 2 * gap, 34, 23,
    record.label === record.prediction ? C.blue : C.orange, true);
}

function node(slide, label, x, y, w, h) {
  const s = slide.shapes.add({ geometry: 'rect', name: label,
    position: { left: x, top: y, width: w, height: h },
    fill: C.pale, line: { fill: C.blue, width: 1.6 } });
  s.text = label;
  s.text.style = { typeface: FONT, fontSize: 29, color: C.navy, bold: true,
    alignment: 'center', verticalAlignment: 'middle', insets: 12, wrap: 'square', autoFit: 'none' };
  return s;
}

const sources = {
  data: 'Liu et al. (2025), A&A 693 A105. https://doi.org/10.1051/0004-6361/202348581\n' +
    'Texto completo: https://arxiv.org/html/2412.02409v2\nDatos y código: https://github.com/cherry0116/RB-C1000\n' +
    'Evidencia local: auditoria/resumen.json, datos_preparados/manifest.csv.',
  prep: 'Evidencia local: ztf/data.py, ztf/prepare.py, auditoria/resumen.json y datos_preparados/preprocess.json.',
  model: 'Dosovitskiy et al. (2021), An Image is Worth 16x16 Words. https://arxiv.org/abs/2010.11929\n' +
    'Evidencia local: ztf/model.py, config.json, experimentos/vit_base_seed42/provenance.json.',
  train: 'Loshchilov y Hutter (2019), Decoupled Weight Decay Regularization. https://arxiv.org/abs/1711.05101\n' +
    'Evidencia local: ztf/train.py, experimentos/vit_base_seed42/history.csv, provenance.json, selection.json.',
  evaluation: 'Evidencia local: experimentos/vit_base_seed42/evaluacion/metrics.json, test_predictions.csv y criterio_ejemplos.txt.\n' +
    'AP: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html',
};

let s = addSlide('Clasificación visual de candidatos ZTF', 50,
  'La observación repetida del cielo genera candidatos cuya variación de brillo puede merecer seguimiento. ' +
  'La sustracción de imágenes también produce residuales espurios que consumen tiempo de revisión. ' +
  'Mi objetivo es asignar una puntuación visual a cada candidato ya recortado para ayudar a priorizar la revisión humana. ' +
  'El ejemplo de la derecha pertenece al entrenamiento y muestra los tres canales científicos de entrada. ' +
  'El sistema clasifica el recorte suministrado. La confirmación de una supernova necesita evidencia astronómica adicional. ' +
  'Presentaré los datos, el modelo compacto y los resultados de una prueba separada.',
  sources.data + '\nImagen de entrada: datos_preparados/images.npy, sample_id=' + evidence.cover.id + ', partición train.', true);
text(s, 'Clasificación visual\nde candidatos ZTF', 56, 46, 1168, 150, 60, C.navy, true);
text(s, 'Priorizar la revisión astronómica', 56, 248, 592, 82, 36, C.blue, true);
text(s, 'Las detecciones espurias consumen\ntiempo de revisión.\n\nEl modelo puntúa candidatos a partir\nde tres imágenes alineadas.', 56, 347, 600, 200, 29);
await triplet(s, evidence.cover, 694, 290, 166, 14, false);
text(s, 'Entrada de un candidato: 3 × 63 × 63', 694, 475, 530, 70, 26, C.gray);
text(s, 'Sergio Bernardo Robles Delgado\nCIMAT, Unidad Zacatecas\nsergio.robles@cimat.mx', 56, 590, 1060, 92, 23, C.gray);

s = addSlide('Datos y particiones por grupos', 70,
  'Usé ZTF-NEWg, publicado por Liu y colaboradores. Reúne 43 mil tripletes de la banda g: 30 mil negativos y 13 mil positivos. ' +
  'Los positivos corresponden a supernovas registradas en TNS y los negativos pueden contener algunas fuentes reales. ' +
  'Cada registro contiene ciencia, referencia y diferencia de 63 por 63 píxeles. ' +
  'Antes de dividir, uní recortes relacionados por campo, CCD y cuadrante, identificador de objeto, hash o centros próximos a 91 segundos de arco. ' +
  'Así obtuve 10 625 grupos y cada grupo queda completo en una partición. La tabla muestra los tamaños reales. ' +
  'Los negativos proceden de los campos 774 a 780 del 2 de enero de 2021, mientras los positivos abarcan otras épocas y regiones. ' +
  'Agrupar reduce fuga observable, pero no elimina ese sesgo de procedencia.',
  sources.data + '\nAgrupamiento: ztf/prepare.py. Recuentos: auditoria/resumen.json.');
text(s, 'ZTF-NEWg, banda g. Liu et al., A&A (2025)', 56, 117, 1168, 48, 27, C.gray);
table(s, [
  ['Partición', 'Bogus', 'Real', 'Total'],
  ['Entrenamiento', '21 163', '9 125', '30 288'],
  ['Validación', '4 539', '1 934', '6 473'],
  ['Prueba', '4 298', '1 941', '6 239'],
], 56, 208, 690, 282, [255, 145, 145, 145], 25);
text(s, '43 000', 808, 184, 416, 84, 70, C.blue, true);
text(s, 'tripletes científicos', 808, 274, 416, 45, 29);
text(s, '30 000 bogus\n13 000 reales\n\n63 × 63 píxeles por canal', 808, 334, 416, 158, 27);
text(s, '10 625 grupos, sin solapamiento entre particiones', 56, 524, 1168, 48, 29, C.blue, true);
text(s, 'Unión por tile, objeto, hash o separación ≤91″', 56, 579, 1168, 42, 27);
text(s, 'Sesgo de clase: distintas fechas y campos. Positivos restringidos a TNS.', 56, 634, 1168, 38, 23, C.orange);

s = addSlide('Preprocesamiento y aumento de datos', 65,
  'Trabajo con canales científicos, no con RGB. Centro ciencia y referencia en su mediana para reducir el nivel de fondo. ' +
  'En diferencia mantengo el centro en cero para conservar el signo físico de los residuales. ' +
  'La escala robusta es 1.4826 por MAD, con desviación estándar como alternativa si MAD es muy pequeña. ' +
  'Después limito a más o menos cien escalas y aplico asinh. La transformación comprime valores extremos y admite intensidades negativas. ' +
  'Calculo todo por ejemplo, sin ajustar estadísticas sobre prueba. La caché conserva float16 y la inferencia reproduce esa cuantización. ' +
  'Durante el entrenamiento aplico flips horizontal y vertical con probabilidad 0.5, usando la misma decisión en los tres canales. ' +
  'Esto mantiene su alineación. Queda pendiente medir por ablación si afecta artefactos orientados del detector.',
  sources.prep);
table(s, [
  ['Canal', 'Centro', 'Motivo'],
  ['Ciencia', 'Mediana', 'Reducir el nivel de fondo'],
  ['Referencia', 'Mediana', 'Reducir el nivel de fondo'],
  ['Diferencia', 'Cero', 'Conservar el signo físico del residual'],
], 56, 158, 1168, 244, [235, 225, 708], 27);
text(s, 's = 1.4826 × MAD, con alternativa σ si MAD ≈ 0', 56, 435, 1168, 48, 29, C.blue, true);
text(s, 'asinh(clip((x − centro) / s, −100, 100))', 56, 492, 1168, 50, 30);
text(s, 'Comprime valores extremos y conserva el signo de diferencia.', 56, 550, 1168, 44, 26);
text(s, 'Flips horizontal y vertical sincronizados, p = 0.5', 56, 608, 1168, 44, 28, C.blue, true);
text(s, 'Mantienen alineados los canales. Su efecto físico requiere una ablación.', 56, 654, 1100, 34, 23, C.gray);

s = addSlide('Un ViT compacto para recortes de 63 × 63', 75,
  'Elegí un transformador de visión para relacionar patrones entre parches que contienen los tres canales. ' +
  'El parche de siete por siete divide exactamente 63, así que produce nueve parches por lado y 81 en total. ' +
  'La proyección convierte los 147 valores de cada parche a dimensión 96. Agrego CLS y posiciones aprendidas para formar 82 tokens. ' +
  'Los cuatro bloques usan normalización previa, atención de cuatro cabezas de dimensión 24 y un MLP de 96 a 288 y de vuelta a 96. ' +
  'Cada subbloque tiene conexión residual y el MLP usa GELU. El CLS normalizado produce un logit. ' +
  'El modelo tiene 395 713 parámetros, dropout 0.1 y entrenamiento desde cero. ' +
  'La versión compacta se ajusta al tamaño de los recortes y al equipo de 6 GB. Es una adaptación propia del principio ViT. ' +
  'No probé superioridad frente a CNN: para ello haría falta entrenar otra arquitectura bajo el mismo protocolo.',
  sources.model);
const a = node(s, 'Triplete\n3 × 63 × 63', 56, 177, 245, 145);
const b = node(s, '81 parches\n7 × 7 × 3', 363, 177, 245, 145);
const c = node(s, '82 tokens\nDimensión 96', 670, 177, 245, 145);
const d = node(s, '4 bloques\n4 cabezas', 977, 177, 245, 145);
for (const [from, to] of [[a, b], [b, c], [c, d]]) s.shapes.connect(from, to, {
  kind: 'straight', fromSide: 'right', toSide: 'left',
  line: { fill: C.blue, width: 2 }, tail: { type: 'triangle', width: 'med', length: 'med' },
});
text(s, 'Proyección a 96', 363, 340, 245, 40, 24, C.gray, false, 'center');
text(s, 'CLS + posición', 670, 340, 245, 40, 24, C.gray, false, 'center');
const out = node(s, 'LN del CLS\nLogit', 977, 410, 245, 108);
s.shapes.connect(d, out, { kind: 'straight', fromSide: 'bottom', toSide: 'top',
  line: { fill: C.blue, width: 2 }, tail: { type: 'triangle', width: 'med', length: 'med' } });
text(s, 'Adaptación del ViT base', 56, 407, 820, 47, 32, C.blue, true);
text(s, '7 divide 63 sin perder bordes\nMLP 96 a 288 a 96, con GELU\nDropout 0.1, sin pesos preentrenados', 56, 467, 820, 133, 28);
text(s, '395 713 parámetros', 56, 621, 1168, 52, 34, C.blue, true);

s = addSlide('Pérdida y selección del modelo', 55,
  'La tarea es binaria y la red devuelve un logit. Por eso uso BCEWithLogits, que incorpora la sigmoide de manera numéricamente estable. ' +
  'El desbalance de entrenamiento da un peso positivo de 21 163 dividido por 9 125, igual a 2.3192. ' +
  'Así aumento el costo relativo de errores sobre positivos. No combino esa ponderación con oversampling o Focal Loss. ' +
  'Entrené con AdamW y batch 128. La validación seleccionó la época 23 por AP y después el umbral que maximiza F1, 0.907804. ' +
  'Ambos quedaron fijos antes de calcular la prueba. El valor sigmoide es una puntuación del modelo, sin calibración como probabilidad astronómica.',
  sources.train + '\nSelección: experimentos/vit_base_seed42/selection.json. Pérdida: ztf/train.py.');
text(s, 'Clasificación binaria con un logit y BCEWithLogits', 56, 148, 1168, 51, 31, C.blue, true);
text(s, 'L(z, y) = −w y log σ(z) − (1−y) log(1−σ(z))', 56, 214, 1168, 63, 34);
text(s, 'w = 21 163 / 9 125 = 2.3192', 56, 295, 1168, 55, 36, C.blue, true);
text(s, 'El desbalance da más peso a errores sobre positivos.\nLa formulación con logits mejora la estabilidad numérica.', 56, 364, 1168, 90, 28);
table(s, [
  ['Etapa', 'Decisión'],
  ['Entrenamiento', 'AdamW, lr = 3×10⁻⁴, batch = 128, AMP'],
  ['Validación', 'Época 23 por AP y umbral 0.907804 por F1'],
  ['Prueba', 'Métricas con checkpoint y umbral congelados'],
], 56, 478, 1168, 169, [275, 893], 25);
text(s, 'Sigmoide: puntuación no calibrada', 56, 666, 1050, 29, 23, C.gray);

s = addSlide('Entrenamiento y señales de sobreajuste', 60,
  'Estas curvas conservan los treinta puntos del historial real. La pérdida de entrenamiento baja de aproximadamente 0.469 a 0.018, ' +
  'mientras la validación termina alrededor de 0.046. Esa separación indica ajuste creciente al entrenamiento, aunque la AP de validación permanezca alta. ' +
  'No afirmo que eliminé el sobreajuste. El protocolo conserva la época 23, con AP de validación 0.998727. ' +
  'Usé tres épocas de warmup, descenso coseno, clipping de gradiente a 1.0 y precisión mixta. ' +
  'Las treinta épocas acumulan 139.3 segundos en entrenamiento y validación sobre la RTX 4050 Laptop de 6 GB. ' +
  'El tiempo excluye auditoría, preparación y elaboración de figuras. AP aquí significa Average Precision para una clasificación binaria, no mAP de detección.',
  sources.train + '\nLos datos de ambas gráficas proceden íntegramente de history.csv. AP según sklearn.average_precision_score.');
// Excel conserva 15 cifras significativas. Ocho decimales bastan para estas
// curvas y dejan el CSV original intacto (error máximo de visualización 5e-9).
const line = (key, color, name) => ({ name, values: H.map(r => Number(r[key].toFixed(8))),
  xValues: H.map(r => r.epoch), line: { style: 'solid', fill: color, width: 2.6 },
  marker: { symbol: 'none' } });
for (const [x, kind, title, min, max, unit, format] of [
  [56, 'loss', 'Pérdida BCE ponderada', 0, 0.5, 0.1, '0.0'],
  [666, 'ap', 'Average Precision', 0.88, 1.00, 0.02, '0.00'],
]) {
  const ch = s.charts.add('scatter', {
    position: { left: x, top: 155, width: 558, height: 390 },
    title, titlePlacement: 'aboveChart',
    titleTextStyle: { typeface: FONT, fontSize: 27, bold: true, fill: C.navy },
    series: [line('train_' + kind, C.blue, 'Entrenamiento'), line('val_' + kind, C.orange, 'Validación')],
    scatterOptions: { style: 'line' }, hasLegend: true,
    legend: { position: 'bottom', overlay: false, textStyle: { typeface: FONT, fontSize: 22, fill: C.navy } },
    xAxis: { visible: true, title: { text: 'Época', textStyle: { typeface: FONT, fontSize: 23, fill: C.navy } },
      min: 0, max: 30, majorUnit: 5, numberFormatCode: '0',
      textStyle: { typeface: FONT, fontSize: 22, fill: C.gray },
      line: { fill: C.gray, width: 1 }, majorGridlines: null },
    yAxis: { visible: true, min, max, majorUnit: unit, numberFormatCode: format,
      textStyle: { typeface: FONT, fontSize: 22, fill: C.gray },
      line: { fill: C.gray, width: 1 }, majorGridlines: { fill: '#E1E8EC', width: 0.6, style: 'solid' } },
    chartFill: C.white, plotAreaFill: C.white, chartLine: { fill: 'none', width: 0 },
  });
  applyPresentationChartFont(ch, { fontFamily: FONT });
}
text(s, 'La brecha de loss persiste al final del entrenamiento', 56, 571, 1168, 50, 30, C.orange, true);
text(s, 'Checkpoint: época 23 por AP de validación\n30 épocas, 139.3 s medidos en RTX 4050 de 6 GB', 56, 631, 1100, 65, 25);

s = addSlide('Retos de ingeniería y decisiones', 60,
  'El trabajo de ingeniería se concentró en la integridad de la entrada y la separación de datos. ' +
  'Primero, evité que componentes relacionadas cruzaran particiones mediante agrupamiento transitivo. ' +
  'Segundo, la falta de Astropy obligó a trabajar con un lector FITS limitado al esquema observado. Comprobé el orden de ejes contra lecturas de bytes big-endian. ' +
  'La comparación completa con Astropy sigue pendiente. Tercero, la caché preprocesada ocupa cerca de un gigabyte y la abro con memoria mapeada para acceder por muestra. ' +
  'Conservo float16 tanto en entrenamiento como en inferencia. Por último, las curvas muestran una brecha de pérdida. ' +
  'Usé dropout y flips, y seleccioné la época por AP de validación. Son medidas de control, no evidencia de que desaparezca la brecha. ' +
  'El registro no muestra falta de VRAM ni mode collapse, por lo que no los presento como problemas ocurridos.',
  sources.prep + '\nLector: ztf/fits.py. Pruebas: tests/test_pipeline.py y tests/test_inference.py. ' +
    'Historial de ejecución: README.md y experimentos/vit_base_seed42/history.csv.');
table(s, [
  ['Reto', 'Respuesta aplicada'],
  ['Fuga entre conjuntos', 'Agrupé tile, objeto, hash y vecinos ≤91″'],
  ['FITS sin Astropy', 'Lector específico y contraste con bytes big-endian'],
  ['Caché de ≈1 GB', 'Memoria mapeada y almacenamiento float16'],
  ['Brecha train/val', 'Dropout, flips y selección de época por AP'],
], 56, 166, 1168, 407, [365, 803], 27);
text(s, 'Pendientes: contraste con Astropy, ablaciones y evaluación externa', 56, 617, 1168, 62, 26, C.orange);

s = addSlide('Resultados en prueba', 70,
  'La evaluación utiliza 6 239 candidatos y 1 594 grupos. El umbral de 0.907804 procede únicamente de validación. ' +
  'El F1 alcanza 98.81 por ciento y AP alcanza 99.73 por ciento. Precisión es 99.17 por ciento y recall 98.45 por ciento. ' +
  'La matriz contiene 4 282 verdaderos negativos, 16 falsos positivos, 30 falsos negativos y 1 911 verdaderos positivos. ' +
  'Como referencia, la media firmada del residual central siete por siete con su propio umbral de validación obtiene F1 de 87.08 por ciento. ' +
  'La mejora en esta partición es 11.73 puntos porcentuales. La exactitud de predecir siempre bogus sería 68.89 por ciento. ' +
  'MCC del ViT es 0.9828 y ROC-AUC es 0.9982. ' +
  'Con 300 remuestras bootstrap por grupos, el intervalo de AP es de 0.9953 a 0.9987 y el de F1 de 0.9840 a 0.9912. ' +
  'Estos intervalos condicionan al modelo y al umbral fijos, y no cubren variación entre semillas ni cambio de dominio.',
  sources.evaluation + '\nReferencia central: baseline_selection.json y apertura 7×7 de difference normalizado.');
text(s, 'F1 ' + pct(M.f1), 56, 140, 700, 78, 64, C.blue, true);
text(s, '6 239 candidatos, 1 594 grupos', 56, 227, 670, 43, 27);
table(s, [
  ['Métrica (%)', 'ViT', 'Residual'],
  ['AP', pct(M.average_precision), pct(B.average_precision)],
  ['Precision', pct(M.precision), pct(B.precision)],
  ['Recall', pct(M.recall), pct(B.recall)],
  ['F1', pct(M.f1), pct(B.f1)],
  ['Exactitud', pct(M.accuracy), pct(B.accuracy)],
], 56, 293, 640, 300, [264, 188, 188], 26);
text(s, 'Matriz de confusión', 760, 157, 464, 48, 30, C.blue, true);
const cm = table(s, [
  ['Etiqueta', 'Pred. 0', 'Pred. 1'],
  ['Bogus (0)', '4 282', '16'],
  ['Real (1)', '30', '1 911'],
], 760, 224, 464, 251, [164, 150, 150], 25);
for (let r = 1; r < 3; r++) for (let c = 1; c < 3; c++) {
  cm.getCell(r, c).text.style = { typeface: FONT, fontSize: 39, bold: true,
    color: r === c ? C.blue : C.orange };
}
text(s, 'Filas: etiqueta del conjunto\nColumnas: predicción', 760, 495, 464, 82, 25, C.gray);
text(s, 'IC 95% por grupos: AP [0.9953, 0.9987], F1 [0.9840, 0.9912]', 56, 617, 1168, 41, 24);
text(s, 'Umbral 0.907804 elegido solo en validación', 56, 664, 1100, 31, 23, C.gray);

s = addSlide('Demo visual: cuatro aciertos de prueba', 45,
  'Los cuatro ejemplos son aciertos del conjunto de prueba. Muestreé dos por clase con semilla 42, usando el mismo criterio guardado en el experimento. ' +
  'Cada grupo muestra ciencia, referencia y diferencia. Los dos superiores tienen etiqueta bogus y predicción cero. ' +
  'Los dos inferiores tienen etiqueta real y predicción uno. y representa la etiqueta del conjunto, pred la clasificación y s la puntuación sigmoide. ' +
  'Las intensidades provienen de la caché preprocesada. Para visualizar uso un rango simétrico por canal según el percentil 99.5 del valor absoluto. ' +
  'Rojo indica diferencia positiva y azul negativa. La visualización no cambia las entradas usadas para evaluar. ' +
  'Los aciertos ilustran el comportamiento, mientras que las métricas anteriores utilizan todos los ejemplos de prueba.',
  sources.evaluation + '\nIDs 3417, 26867, 38288 y 30656. Píxeles: datos_preparados/images.npy.\n' +
    'Criterio y valores por ejemplo: documentacion/presentacion_final/evidence.json.');
text(s, 'Dos por clase, muestreo aleatorio con semilla 42', 56, 114, 1168, 42, 27, C.gray);
await triplet(s, evidence.correct[0], 56, 200);
await triplet(s, evidence.correct[1], 696, 200);
await triplet(s, evidence.correct[2], 56, 465);
await triplet(s, evidence.correct[3], 696, 465);

s = addSlide('Casos de falla y alcance del resultado', 50,
  'Presento el falso positivo y el falso negativo de mayor confianza de cada tipo. ' +
  'En el ID 18434, un negativo del conjunto recibe una puntuación de aproximadamente 0.9999. El residual central compacto podría imitar una fuente real. ' +
  'Otra hipótesis es una etiqueta negativa ruidosa. En el ID 36215, un positivo recibe una puntuación de aproximadamente 0.0002. ' +
  'Su residual complejo, con componente negativa central y señal positiva próxima, podría confundirse con un defecto de sustracción. ' +
  'Estas interpretaciones necesitan revisión experta y no establecen la causa física. No usé estos casos para reajustar el modelo. ' +
  'Concluyo que el ViT discrimina bien en esta partición interna. Para valorar uso astronómico hacen falta datos externos más equilibrados, ' +
  'calibración, otras semillas y ablaciones. El clasificador prioriza candidatos recortados y su puntuación no confirma una supernova.',
  sources.evaluation + '\nFallos: IDs 18434 y 36215. Limitaciones: README.md, articulo_ztf_vit_rmf.tex y Liu et al. §2.');
text(s, 'FP y FN de mayor confianza por tipo', 56, 114, 1168, 42, 27, C.gray);
await triplet(s, evidence.failures[0], 56, 210);
await triplet(s, evidence.failures[1], 696, 210);
text(s, 'FP: residual central compacto', 56, 443, 550, 43, 29, C.orange, true);
text(s, 'Puede imitar una fuente real.\nTambién cabe ruido de etiqueta.', 56, 496, 550, 86, 27);
text(s, 'FN: residual complejo', 696, 443, 528, 43, 29, C.orange, true);
text(s, 'Posible confusión con sustracción.\nRequiere revisión experta.', 696, 496, 528, 86, 27);
text(s, 'F1 interno de 98.81%. Falta validación externa.', 56, 606, 1168, 48, 32, C.blue, true);
text(s, 'Las interpretaciones son hipótesis. Las imágenes no determinan la causa física.', 56, 661, 1100, 34, 23, C.gray);

if (pres.slides.items.length !== 10) throw new Error('La entrega debe tener 10 diapositivas');
if (narration.reduce((a, n) => a + n.seconds, 0) !== 600) throw new Error('El guion debe sumar 10 minutos');

await fs.writeFile(path.join(EVIDENCE_DIR, 'guion_presentacion_final.md'),
  '# Guion de exposición: ZTF–ViT\n\nDuración sugerida: 10 minutos. El PowerPoint contiene estas mismas notas.\n\n' +
  narration.map(n => '## ' + n.slide + '. ' + n.title + ' (' + n.seconds + ' s)\n\n' +
    n.talk + '\n\nFuentes:\n' + n.sources).join('\n\n'), 'utf8');
await fs.writeFile(path.join(TMP, 'notes.json'), JSON.stringify(narration, null, 2));
for (let i = 0; i < pres.slides.items.length; i++) {
  const blob = await pres.export({ slide: pres.slides.items[i], format: 'png', scale: 1.4 });
  await fs.writeFile(path.join(TMP, 'slide-' + String(i + 1).padStart(2, '0') + '.png'),
    new Uint8Array(await blob.arrayBuffer()));
  console.log('Diapositiva ' + (i + 1) + '/10 renderizada');
}
const candidate = path.join(TMP, 'candidato.pptx');
await (await PresentationFile.exportPptx(pres)).save(candidate);
// Datos literales del CSV, con un workbook nuevo por gráfica para Editar datos.
// No hay fórmulas o vínculos de un libro original que deban conservarse.
const portableCandidate = path.join(TMP, 'candidato_con_datos_editables.pptx');
const packaged = spawnSync(RUNTIME_PYTHON, [
  path.join(SKILL, 'container_tools/materialize_literal_chart_workbooks.py'),
  candidate, portableCandidate, '--workspace', ROOT,
  '--receipt', path.join(TMP, 'chart-data-snapshot.json'),
], { encoding: 'utf8', maxBuffer: 16 * 1024 * 1024, timeout: 120000 });
if (packaged.status !== 0) throw new Error('Error al incorporar datos de las gráficas: ' + packaged.stdout + packaged.stderr);
console.log('Workbooks de gráficas incorporados');
const finalPath = path.join(OUTPUT, 'presentacion_ztf_vit_final.pptx');
let finalized;
try {
  finalized = await finalizePresentation({
    workspaceDir: ROOT, candidatePath: portableCandidate, finalPath, pythonExecutable: RUNTIME_PYTHON,
    integrityValidatorPath: path.join(SKILL, 'container_tools/inspect_presentation_package_integrity.py'),
    layoutValidatorPath: path.join(SKILL, 'container_tools/inspect_presentation_layout_geometry.py'),
    layoutArgs: ['--expected-slide-size-emu', '12192000,6858000',
      '--validate-bullet-geometry', '--validate-heading-fit',
      ...[2, 3, 5, 7, 8].flatMap(n => ['--require-native-table-slide', String(n)])],
    explicitTotalSlideCount: 10, requiredNativeTableOwnerSlides: [2, 3, 5, 7, 8],
    requiredNativeChartOwnerSlides: [6], materializeLiteralChartWorkbooks: false,
    fontPolicy: { basis: 'design', families: [FONT] },
    verifyArtifactToolImport: true, receiptPath: path.join(TMP, 'validation.json'),
  });
} catch (error) {
  // Solo publicación por copia si Windows rechaza el hard link DESPUÉS de
  // superar los controles. Nunca se omiten fallos de validación.
  if (error.code !== 'EPERM' || error.syscall !== 'link' || error.dest !== finalPath ||
      !error.path?.endsWith('.validated')) throw error;
  // El finalizador elimina .validated en finally. portableCandidate es la
  // fuente de esos mismos bytes, comprobada por el finalizador antes de link.
  const validBytes = await fs.readFile(portableCandidate);
  await fs.copyFile(portableCandidate, finalPath, fsConstants.COPYFILE_EXCL);
  if (hash(validBytes) !== hash(await fs.readFile(finalPath))) throw new Error('La copia final difiere');
  finalized = { finalPath, sha256: hash(validBytes),
    publication: 'Copia idéntica de .validated tras fallo de hard link en Windows',
    completedChecks: 'Integridad, geometría, tipografía, gráficos, workbooks e importación Artifact Tool' };
  await fs.writeFile(path.join(TMP, 'validation_copy_fallback.json'), JSON.stringify(finalized, null, 2));
}
console.log('FINALIZADO', JSON.stringify(finalized));
const reopened = await PresentationFile.importPptx(await FileBlob.load(finalPath));
await fs.mkdir(path.join(TMP, 'final_render'), { recursive: true });
for (let i = 0; i < reopened.slides.items.length; i++) {
  const png = await reopened.export({ slide: reopened.slides.items[i], format: 'png', scale: 1.4 });
  await fs.writeFile(path.join(TMP, 'final_render', 'slide-' + String(i + 1).padStart(2, '0') + '.png'),
    new Uint8Array(await png.arrayBuffer()));
}
console.log('Las 10 diapositivas finales se reabrieron y renderizaron');
