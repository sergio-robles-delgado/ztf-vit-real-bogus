import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const RUNTIME = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1116-1220-0_26.1116.1220.0_x64__3k8sg7r9htsxt/dependencies';
const SKILL = 'C:/Users/sergi/.codex/plugins/cache/openai-primary-runtime/presentations/26.1116.12020/skills/presentations';
process.env.RUNTIME_NODE_MODULES = path.join(RUNTIME, 'node/node_modules');
const req = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, '__runtime__.cjs'));
const { FileBlob, PresentationFile } = await import(pathToFileURL(req.resolve('@oai/artifact-tool')).href);
const { finalizePresentation } = await import(pathToFileURL(path.join(SKILL, 'container_tools/artifact_tool_utils.mjs')).href);
const SOURCE = path.join(ROOT, 'articulo y presentacion/presentacion_ztf_vit_final.pptx');
const revision = process.env.ZTF_CLASSES_REVISION ?? '01';
const TMP = path.join(ROOT, 'tmp/clases_aclaradas_20261117', revision);
const OUT = path.join(ROOT, 'documentacion/presentacion_final/clases_aclaradas_' + revision);
await fs.mkdir(TMP, { recursive: true });
await fs.mkdir(OUT, { recursive: true });
const sourceBytes = await fs.readFile(SOURCE);
const hash = b => createHash('sha256').update(b).digest('hex');
const p = await PresentationFile.importPptx(await FileBlob.load(SOURCE));
const inspection = await p.inspect({
  select: '$.slides[*]',
  include: ['id', 'index', 'layout', 'title', 'elements.id', 'elements.kind',
    'elements.text', 'elements.position', 'elements.style', 'notes.id', 'notes.text'],
});
await fs.writeFile(path.join(TMP, 'before.ndjson'), inspection.ndjson, 'utf8');
const records = inspection.records;
if (!Array.isArray(records) || records.length !== 10) throw new Error('Se esperan diez diapositivas');

if (process.argv.includes('--inspect')) {
  for (const row of records) {
    if (![0, 1, 3, 4, 7, 8, 9].includes(row.index)) continue;
    console.log(JSON.stringify({ slide: row.index + 1, id: row.id, layout: row.layout,
      elements: row.elements.filter(e => e.kind === 'textbox' || e.kind === 'table' || e.kind === 'shape')
        .map(e => ({ id: e.id, kind: e.kind, text: e.text, position: e.position, style: e.style })) }));
    const slide = p.resolve(row.id);
    const png = await p.export({ slide, format: 'png', scale: 1.25 });
    await fs.writeFile(path.join(TMP, 'before-' + (row.index + 1) + '.png'), new Uint8Array(await png.arrayBuffer()));
  }
  console.log('Masters:', p.masters.items.length, 'layouts:', p.layouts.items.length);
  process.exit(0);
}

const C = { navy: '#16384D', blue: '#16688A', orange: '#B45C1F', gray: '#51636E' };
const changes = [];
const rowFor = n => records[n - 1];
const slideFor = n => p.resolve(rowFor(n).id);
function shapeFor(n, oldText) {
  const matches = rowFor(n).elements.filter(e => e.text === oldText);
  if (matches.length !== 1) throw new Error('Anchor no único: ' + n + ': ' + oldText);
  return p.resolve(matches[0].id);
}
function textStyle(size, color = C.navy, bold = false, alignment = 'left') {
  return { typeface: 'Arial', fontSize: size, color, bold, alignment,
    autoFit: 'none', wrap: 'square', insets: 0, verticalAlignment: 'top' };
}
function replace(n, before, after, size, color = C.navy, bold = false, position) {
  const shape = shapeFor(n, before);
  shape.text = after;
  shape.text.style = textStyle(size, color, bold);
  if (position) shape.position = position;
  changes.push({ slide: n, before, after });
  return shape;
}
function addText(n, value, x, y, w, h, size, color = C.navy, bold = false) {
  const shape = slideFor(n).shapes.add({ geometry: 'textbox', name: value.slice(0, 65),
    position: { left: x, top: y, width: w, height: h },
    fill: 'none', line: { fill: 'none', width: 0 } });
  shape.text = value;
  shape.text.style = textStyle(size, color, bold);
  changes.push({ slide: n, after: value });
  return shape;
}
function note(n, talk) {
  const original = rowFor(n).notes.text;
  const sourcesAt = original.indexOf('\n\nFuentes y evidencia:');
  if (sourcesAt < 0) throw new Error('Faltan fuentes en nota ' + n);
  const timing = original.split('\n\n', 1)[0];
  slideFor(n).speakerNotes.text = timing + '\n\n' + talk + original.slice(sourcesAt);
}
function addNote(n, sentence) {
  const original = rowFor(n).notes.text;
  const body = original.slice(original.indexOf('\n\n') + 2, original.indexOf('\n\nFuentes y evidencia:'));
  note(n, body + ' ' + sentence);
}

replace(1, 'Las detecciones espurias consumen\ntiempo de revisión.\n\nEl modelo puntúa candidatos a partir\nde tres imágenes alineadas.',
  'Las detecciones espurias consumen\ntiempo de revisión.\nLa red clasifica los recortes.', 29, C.navy, false,
  { left: 56, top: 347, width: 620, height: 110 });
addText(1, '0 = bogus: detección espuria\n1 = real: candidato del conjunto', 56, 475, 620, 85, 27, C.blue, true);
replace(1, 'Entrada de un candidato: 3 × 63 × 63', 'Entrada: triplete de 3 × 63 × 63', 26, C.gray, false,
  { left: 694, top: 475, width: 530, height: 40 });
addText(1, 'Salida: puntuación para clasificar\ncomo bogus (0) o real (1)', 694, 523, 530, 60, 25, C.gray);
note(1, 'La red ayuda a priorizar la revisión de candidatos astronómicos. Aprende patrones visuales que permiten separar las dos etiquetas del conjunto: cero es bogus, una detección espuria; uno es real, un candidato positivo. En estos datos los positivos corresponden a supernovas registradas en TNS. Recibe tres recortes alineados: ciencia, referencia y diferencia, ya calculada antes de entrar al modelo. Produce una puntuación y un umbral la convierte en clase. Su utilidad es filtrar y ordenar candidatos para revisión humana. La puntuación no confirma por sí misma una supernova ni mejora las imágenes. El ejemplo de entrada procede del entrenamiento.');

const dataTable = p.resolve(rowFor(2).elements.find(e => e.kind === 'table').id);
dataTable.getCell(0, 1).value = 'Bogus (0)';
dataTable.getCell(0, 2).value = 'Real (1)';
for (const c of [1, 2]) dataTable.getCell(0, c).text.style = textStyle(25, '#FFFFFF', true);
replace(2, '30 000 bogus\n13 000 reales\n\n63 × 63 píxeles por canal',
  'Clase 0: bogus (30 000)\nClase 1: real (13 000)\n\nReales: supernovas de TNS', 25);
replace(2, 'Sesgo de clase: distintas fechas y campos. Positivos restringidos a TNS.',
  '«Real» es una etiqueta del dataset. La red no confirma una supernova.', 23, C.orange);
addNote(2, 'Las clases son cero para bogus y uno para real; real es la etiqueta de este conjunto, no una confirmación física emitida por la red.');

replace(4, 'Adaptación del ViT base', 'Aprende a separar reales de espurios', 32, C.blue, true);
replace(4, '7 divide 63 sin perder bordes\nMLP 96 a 288 a 96, con GELU\nDropout 0.1, sin pesos preentrenados',
  'Combina los patrones de los tres canales\n7 divide 63 sin perder bordes\nMLP 96 → 288 → 96, con GELU\nDropout 0.1; entrenamiento desde cero', 27);
addText(4, 'Puntuación + umbral:\nbogus (0) o real (1)', 956, 540, 268, 68, 23, C.gray);
const parameterBox = shapeFor(4, '395 713 parámetros');
parameterBox.position = { left: 56, top: 621, width: 430, height: 52 };
addText(4, 'La diferencia ya está calculada.\nLa red aprende a asignar una clase.', 520, 619, 704, 55, 23, C.gray);
addNote(4, 'Durante el entrenamiento ajusta sus pesos para reconocer patrones que distinguen las etiquetas. La sigmoide convierte el logit en una puntuación y el umbral de validación produce cero o uno.');

replace(5, 'Clasificación binaria con un logit y BCEWithLogits',
  'BCEWithLogits: bogus (0) y real (1)', 31, C.blue, true);
addNote(5, 'En la fórmula y vale cero para bogus y uno para real. Se predice real cuando la puntuación alcanza el umbral fijado en validación.');

const confusion = p.resolve(rowFor(8).elements.find(e => e.kind === 'table' && e.text.startsWith('Etiqueta\t')).id);
confusion.getCell(0, 1).value = 'Bogus (0)';
confusion.getCell(0, 2).value = 'Real (1)';
for (const c of [1, 2]) confusion.getCell(0, c).text.style = textStyle(25, '#FFFFFF', true);
addNote(8, 'Las columnas nombran la clase predicha: bogus es cero y real es uno; las filas indican la etiqueta del conjunto.');

replace(9, 'Dos por clase, muestreo aleatorio con semilla 42',
  '0 = bogus, 1 = real. y: etiqueta, pred: predicción, s: puntuación.', 25, C.gray);
addNote(9, 'Para presentar los ejemplos puede decirse: los dos superiores son detecciones espurias correctamente descartadas y los dos inferiores son candidatos reales correctamente reconocidos según las etiquetas.');

replace(10, 'FP y FN de mayor confianza por tipo',
  'Falso positivo y falso negativo: dos errores reales', 27, C.gray);
replace(10, 'FP: residual central compacto', 'Falso positivo: bogus predicho real', 27, C.orange, true);
replace(10, 'FN: residual complejo', 'Falso negativo: real predicho bogus', 27, C.orange, true);
replace(10, 'Puede imitar una fuente real.\nTambién cabe ruido de etiqueta.',
  'El residual compacto puede imitar una fuente.\nTambién cabe ruido de etiqueta.', 25);
addNote(10, 'Falso positivo significa que una etiqueta bogus se predice como real. Falso negativo significa que una etiqueta real se predice como bogus.');

const after = await p.inspect({ select: '$.slides[*]', include: ['id', 'index', 'title',
  'elements.id', 'elements.kind', 'elements.text', 'elements.position', 'notes.text'] });
await fs.writeFile(path.join(TMP, 'after.ndjson'), after.ndjson, 'utf8');
await fs.writeFile(path.join(TMP, 'changes.json'), JSON.stringify(changes, null, 2), 'utf8');
const exportedPath = path.join(TMP, 'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(exportedPath);
// La importación no conserva los workbooks. Se restituyen las partes originales
// de las dos gráficas, sin regenerar puntos ni sustituir libros por snapshots.
const candidatePath = path.join(TMP, 'candidate_preserved.pptx');
const restored = spawnSync(path.join(RUNTIME, 'python/python.exe'), ['-B',
  path.join(ROOT, 'scripts/presentation/preserve_chart_parts.py'), SOURCE, exportedPath, candidatePath],
  { encoding: 'utf8', maxBuffer: 1024 * 1024, timeout: 30000 });
if (restored.status !== 0) throw new Error('No se conservaron las gráficas originales: ' + restored.stdout + restored.stderr);
console.log(restored.stdout.trim());
if (hash(sourceBytes) !== hash(await fs.readFile(SOURCE))) throw new Error('El respaldo original cambió');
console.log(JSON.stringify({ candidatePath, slides: p.slides.items.length, sourceSha256: hash(sourceBytes) }));
if (process.argv.includes('--draft-only')) process.exit(0);

const finalPath = path.join(OUT, 'presentacion_ztf_vit_clases_aclaradas.pptx');
const result = await finalizePresentation({
  workspaceDir: ROOT, candidatePath, finalPath,
  pythonExecutable: path.join(RUNTIME, 'python/python.exe'),
  integrityValidatorPath: path.join(SKILL, 'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath: path.join(SKILL, 'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs: ['--expected-slide-size-emu', '12192000,6858000',
    '--validate-bullet-geometry', '--validate-heading-fit',
    ...[2, 3, 5, 7, 8].flatMap(n => ['--require-native-table-slide', String(n)])],
  explicitTotalSlideCount: 10, requiredNativeTableOwnerSlides: [2, 3, 5, 7, 8],
  requiredNativeChartOwnerSlides: [6], requiredEmbeddedWorkbookChartOwnerSlides: [6],
  materializeLiteralChartWorkbooks: false,
  fontPolicy: { basis: 'reference', families: ['Arial'], referencePath: SOURCE, referenceSha256: hash(sourceBytes) },
  verifyArtifactToolImport: true, receiptPath: path.join(TMP, 'validation.json'),
});
console.log('FINALIZADO', JSON.stringify(result));
const reopened = await PresentationFile.importPptx(await FileBlob.load(finalPath));
await fs.mkdir(path.join(TMP, 'final_render'), { recursive: true });
for (let i = 0; i < reopened.slides.items.length; i++) {
  const png = await reopened.export({ slide: reopened.slides.items[i], format: 'png', scale: 1.4 });
  await fs.writeFile(path.join(TMP, 'final_render', 'slide-' + String(i + 1).padStart(2, '0') + '.png'),
    new Uint8Array(await png.arrayBuffer()));
}
const finalRows = (await reopened.inspect({ select: '$.slides[*]', include: ['index', 'title', 'notes.text'] })).records;
let guide = '# Guion de exposición: ZTF–ViT\n\n10 diapositivas; duración orientativa: 10 minutos.\n\n' +
  'Clases: **0 = bogus (detección espuria)** y **1 = real (candidato positivo del conjunto)**. ' +
  'La red aprende patrones visuales y asigna una puntuación; el umbral produce la clase. ' +
  'La diferencia de imágenes ya es parte de la entrada.\n\n';
for (const row of finalRows) guide += '## ' + (row.index + 1) + '. ' +
  (row.index === 0 ? 'Clasificación visual de candidatos ZTF' : (row.title ?? '')) + '\n\n' + row.notes.text + '\n\n';
await fs.writeFile(path.join(OUT, 'guion_presentacion_clases_aclaradas.md'), guide, 'utf8');
if (hash(sourceBytes) !== hash(await fs.readFile(SOURCE))) throw new Error('El original cambió al finalizar');
console.log('Reabiertas y renderizadas las diez diapositivas; original conservado.');
