import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import { constants as fsConstants } from 'node:fs';
import { createHash } from 'node:crypto';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const RUNTIME = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt/dependencies';
const SKILL = 'C:/Users/sergi/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
process.env.RUNTIME_NODE_MODULES = path.join(RUNTIME, 'node/node_modules');
const requireRuntime = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, '__runtime__.cjs'));
const { Presentation, PresentationFile } = await import(pathToFileURL(requireRuntime.resolve('@oai/artifact-tool')).href);
const { finalizePresentation } = await import(pathToFileURL(path.join(SKILL, 'container_tools/artifact_tool_utils.mjs')).href);
const OUT = path.join(ROOT, 'documentacion');
const TMP = path.join(ROOT, 'tmp/presentacion');
await fs.mkdir(TMP, { recursive: true });
await fs.mkdir(OUT, { recursive: true });
const result = JSON.parse(await fs.readFile(path.join(ROOT, 'experimentos/vit_base_seed42/evaluacion/metrics.json'), 'utf8'));
const pres = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const C = { navy: '#153A50', blue: '#176B98', orange: '#B96724', gray: '#526B79', pale: '#EDF4F8' };
const notes = [];
function text(slide, value, x, y, w, h, size=26, color=C.navy, bold=false) {
  const s = slide.shapes.add({ geometry: 'textbox', position: { left: x, top: y, width: w, height: h },
    fill: 'none', line: { fill: 'none', width: 0 } });
  s.text = value;
  s.text.style = { typeface: 'Arial', fontSize: size, bold, color, autoFit: 'none',
                   wrap: 'square', insets: 0, verticalAlignment: 'top' };
  return s;
}
function rect(slide, x,y,w,h, fill, stroke='none') {
  return slide.shapes.add({ geometry:'rect', position:{left:x,top:y,width:w,height:h}, fill,
                           line:{fill:stroke,width:stroke==='none'?0:1} });
}
function slide(title, seconds, narration, source='') {
  const s = pres.slides.add();
  s.background.fill = '#FFFFFF';
  rect(s, 56, 40, 64, 5, C.orange);
  text(s, title, 56, 61, 1168, 68, 39, C.navy, true);
  text(s, String(pres.slides.items.length).padStart(2,'0'), 1180, 672, 45, 22, 16, C.gray);
  const note = `Tiempo sugerido: ${seconds} segundos.\n\n${narration}\n\nFuentes/evidencia: ${source}`;
  s.speakerNotes.text = note;
  notes.push({ number:pres.slides.items.length, title, seconds, narration, source });
  return s;
}
async function img(s, relative, x,y,w,h) {
  const bytes = await fs.readFile(path.join(ROOT,relative));
  s.images.add({ blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),
    contentType:'image/png', alt:path.basename(relative), fit:'contain',
    position:{left:x,top:y,width:w,height:h} });
}
function table(s, values, x,y,w,h) {
  const t=s.tables.add({ rows:values.length, columns:values[0].length, left:x,top:y,width:w,height:h,values });
  t.borders.assign({fill:'#D2DFE7',width:1,style:'solid'});
  for(let r=0;r<values.length;r++) for(let c=0;c<values[0].length;c++) {
    const cell=t.getCell(r,c);
    cell.fill=r===0?C.navy:(r%2?C.pale:'#FFFFFF');
    cell.text.style={typeface:'Arial',fontSize:23,color:r===0?'#FFFFFF':C.navy,bold:r===0};
  }
  return t;
}

let s=slide('Filtrar candidatos astronómicos con ViT',50,
  'La observación repetida del cielo produce candidatos que requieren decidir cuáles merecen revisión. Parte de las detecciones proviene de defectos de sustracción y del fondo. Este proyecto asigna una puntuación visual a candidatos ya recortados. Usé un Vision Transformer compacto, entrenado desde cero con tres canales científicos. El objetivo es priorizar revisión astronómica, sin afirmar que el modelo confirma una supernova. Presentaré la preparación de los datos, la arquitectura, la evaluación separada y sus fallos.',
  'Liu et al. (2025), DOI 10.1051/0004-6361/202348581; README.md.');
text(s,'Priorizar la revisión humana de candidatos\na partir de ciencia, referencia y diferencia',56,175,1040,100,36,C.navy,true);
rect(s,56,321,8,154,C.orange);
text(s,'Tarea',86,319,600,40,23,C.orange,true);
text(s,'Clasificación binaria de un recorte\nReal del conjunto / detección espuria',86,367,870,100,31);
text(s,'Vision Transformer compacto · 395,713 parámetros',56,530,1100,45,27,C.blue);
text(s,'Sergio Bernardo Robles Delgado\nProyecto final de Visión Computacional · 16 noviembre 2026',56,603,1050,50,20,C.gray);

s=slide('43,000 tripletes de la banda g de ZTF',60,
 'Los datos proceden de ZTF-NEWg del trabajo de Liu y colaboradores. Hay treinta mil negativos y trece mil positivos. Cada ejemplo tiene ciencia, referencia y diferencia, con 63 por 63 píxeles por canal. No son imágenes RGB: el canal de diferencia ya viene del procesamiento astronómico y no lo reconstruí restando las otras imágenes. Los positivos son supernovas registradas en TNS. Los negativos fueron seleccionados entre detecciones candidatas y pueden contener algunas fuentes reales; la etiqueta es una referencia del dataset, no una verificación física independiente.',
 'Liu et al., §2 y §4.1; auditoria/resumen.json; ejemplos de train.');
text(s,'30,000 bogus (0)     +     13,000 reales (1)',56,153,1168,50,34,C.blue,true);
await img(s,'documentacion/figuras/datos_horizontal.png',56,228,1168,300);
text(s,'3 canales científicos · 63×63 píxeles · candidatos ya centrados',56,555,1168,40,28);
text(s,'Sesgos: positivos de TNS; negativos con posible ruido de etiquetas',56,612,1168,35,23,C.gray);

s=slide('Separar grupos relacionados antes de entrenar',60,
 'Una división aleatoria por filas podría colocar objetos relacionados o partes de la misma referencia a ambos lados. Construí componentes conexas usando campo, CCD y cuadrante, identidad del objeto, imágenes exactas y centros separados por hasta 91 segundos de arco. El radio supera la diagonal del recorte. Cada componente queda en una única partición. Encontré 4,733 pares vecinos. Verifiqué todos los píxeles y no hubo NaN, infinitos ni canales constantes. Esta separación reduce fuga observable, pero no elimina el sesgo entre procedencias de ambas clases ni sustituye una validación externa.',
 'ztf/prepare.py: related_groups, assign_splits; tests/test_pipeline.py; auditoria/resumen.json.');
table(s,[['Partición','Bogus','Real','Total'],['Entrenamiento','21,163','9,125','30,288'],['Validación','4,539','1,934','6,473'],['Prueba','4,298','1,941','6,239']],56,166,1168,242);
text(s,'Unir por tile, objeto, hash o proximidad ≤91″',56,452,1168,45,30,C.blue,true);
text(s,'10,625 grupos · 4,733 pares vecinos · ninguna componente cruza particiones',56,513,1168,70,26);
text(s,'No finitos: 0     Canales constantes: 0     Tripletes duplicados: 0',56,610,1168,35,23,C.gray);

s=slide('Conservar el registro espacial y el signo',60,
 'A cada canal le asigné una escala robusta basada en MAD, con desviación estándar como alternativa cuando MAD es muy pequeña. Centro ciencia y referencia por su mediana. En diferencia no resto la mediana: mantengo el cero y el signo físicos. La transformación asinh comprime valores extremos y admite valores negativos. No ajusto estadísticas con test. Los flips horizontal y vertical se aplican de la misma forma en los tres canales. Evité colores RGB y recortes que destruyeran la correspondencia. No afirmo que todos los artefactos del detector sean invariantes a estas transformaciones; falta una ablación específica.',
 'ztf/data.py: preprocess, augment_batch; pruebas de signo e igualdad caché/inferencia.');
text(s,'Escala robusta por canal\ns = 1.4826 × MAD',56,174,500,88,31,C.blue,true);
text(s,'Science / Reference: restar mediana\nDifference: conservar cero\n\nasinh(clip(z, −100, 100))',56,301,570,180,27);
await img(s,'documentacion/figuras/normalizacion.png',670,177,554,325);
text(s,'Flips sincronizados entre canales · sin recortes ni transformaciones de color',56,566,1168,70,28);

s=slide('ViT compacto: 81 parches y cuatro bloques',75,
 'El parche de siete por siete divide exactamente el recorte: nueve parches por lado y 81 en total. Cada parche contiene 147 valores y se proyecta a dimensión 96. Agrego CLS y posiciones aprendidas, formando 82 tokens. Cada bloque normaliza y calcula Q, K y V para cuatro cabezas, de dimensión 24. Las similitudes entre consultas y claves ponderan los valores; luego hay una conexión residual. Otro LayerNorm y un MLP con GELU completan el bloque y otra residual. Después de cuatro bloques, el CLS normalizado produce un logit. Los tamaños son una adaptación propia, no el ViT grande del artículo ni una demostración de superioridad frente a CNN.',
 'ztf/model.py: CompactViT, Attention, Block. Dosovitskiy et al. (2021), arXiv:2010.11929.');
await img(s,'documentacion/figuras/arquitectura.png',56,158,1168,357);
text(s,'Atención: softmax(QKᵀ / √d) V     ·     d = 24 por cabeza',56,553,1168,45,29,C.blue,true);
text(s,'96 dimensiones · MLP 96→288→96 · dropout 0.1 · entrenamiento desde cero',56,615,1168,35,24,C.gray);

s=slide('Entrenar con pérdida ponderada y validación',65,
 'La salida es un logit y uso BCEWithLogits para estabilidad numérica. El peso positivo es la razón entre negativos y positivos de entrenamiento: 2.3192. Esto aumenta el costo relativo de perder positivos; no añadí Focal Loss ni oversampling a la vez. Usé AdamW, warmup, descenso coseno, dropout y flips. Las curvas muestran aprendizaje rápido y luego una separación de pérdidas, por lo que no afirmo ausencia de sobreajuste. El checkpoint se eligió en la época 23 por AP de validación. Las treinta épocas acumularon 139.3 segundos en las etapas medidas; la primera fue más lenta por inicialización y lectura.',
 'history.csv; provenance.json; ztf/train.py; Loshchilov y Hutter (2019), arXiv:1711.05101.');
text(s,'BCEWithLogits · peso positivo = 21,163 / 9,125 = 2.3192',56,155,1168,45,29,C.blue,true);
text(s,'AdamW · lr 3×10⁻⁴ · batch 128 · máximo 30 épocas · AMP',56,215,1168,40,26);
await img(s,'documentacion/figuras/curvas_horizontal.png',56,286,1168,325);
text(s,'Checkpoint: época 23 por AP de validación · 139.3 s medidos · RTX 4050',56,626,1168,30,22,C.gray);

s=slide('Prueba separada: F1 de 98.81%',75,
 'Una vez elegido el checkpoint, escogí el umbral que maximiza F1 en validación: 0.907804. Lo congelé antes de abrir prueba. En 6,239 candidatos hubo 1,911 verdaderos positivos, 30 falsos negativos, 16 falsos positivos y 4,282 verdaderos negativos. La precisión fue 99.17 por ciento y el recall 98.45. AP fue 0.9973 y se calcula sin un umbral fijo. Como referencia, una regla basada en el residual central obtuvo F1 de 87.08 por ciento; no es una comparación con otra red. Los intervalos bootstrap por grupo reflejan variación de esta prueba condicionada al modelo, no incertidumbre de otras épocas o telescopios.',
 'evaluacion/metrics.json y test_predictions.csv; selection.json. AP: documentación oficial de sklearn.average_precision_score.');
text(s,'Precision 99.17%      Recall 98.45%      AP 0.9973',56,151,1168,48,33,C.blue,true);
await img(s,'experimentos/vit_base_seed42/evaluacion/metricas.png',56,221,1168,366);
text(s,'Umbral de validación: 0.907804 · 16 FP / 30 FN · residual central: F1 87.08%',56,621,1168,32,23,C.gray);

s=slide('Cuatro aciertos de prueba',45,
 'Estos son cuatro aciertos de prueba, dos por clase. Los seleccioné al azar con semilla fija dentro de los aciertos, en lugar de escoger únicamente los de mayor confianza. Cada grupo contiene ciencia, referencia y diferencia, con la etiqueta, predicción y puntuación. La figura muestra entradas normalizadas. Los ejemplos sirven para reconocer los patrones que maneja el sistema, pero la valoración cuantitativa procede de todo el conjunto de prueba. Una puntuación alta no confirma la naturaleza física de la fuente.',
 'evaluacion/criterio_ejemplos.txt; documentacion/figuras/aciertos_horizontal.png; selección de semilla 42.');
await img(s,'documentacion/figuras/aciertos_horizontal.png',56,150,1168,438);
text(s,'Dos por clase · selección aleatoria fija entre aciertos · s: puntuación no calibrada',56,619,1168,35,23,C.gray);

s=slide('Dos fallos que requieren revisión',65,
 'Aquí muestro el falso positivo y falso negativo de mayor confianza por tipo. En el falso positivo se ve un residual central positivo compacto; podría parecerse a una fuente real y también cabe la hipótesis de una etiqueta negativa ruidosa. En el falso negativo se aprecia un residual complejo con estructura negativa central y señal cercana. Podría confundirse con un defecto de sustracción. Son interpretaciones visuales, no causas verificadas. Harían falta revisión experta y datos adicionales para decidir. Estos fallos no se utilizaron para volver a ajustar el modelo después de examinar la prueba.',
 'evaluacion/fallos.csv; IDs 18434 y 36215; etiquetas originales del dataset.');
await img(s,'documentacion/figuras/fallos_horizontal.png',56,150,1168,320);
text(s,'FP: residual central positivo',56,493,552,44,28,C.orange,true);
text(s,'Confusión morfológica o etiqueta ruidosa\nHipótesis pendiente de revisión experta',56,547,552,80,25);
text(s,'FN: estructura residual compleja',670,493,554,44,28,C.orange,true);
text(s,'Posible confusión con sustracción\nLa causa física no está confirmada',670,547,554,80,25);

s=slide('Resultado interno y límites de uso',45,
 'El resultado es un pipeline completo: audita datos, separa grupos, entrena un ViT desde cero y genera inferencia visual desde FITS. En esta partición logra F1 de 98.81 por ciento y mejora frente a una regla central. La principal limitación es que clase y procedencia están asociadas: negativos de una fecha y campos específicos frente a positivos de otras regiones y épocas. Antes de extrapolar harían falta datos externos más equilibrados, revisión de etiquetas, calibración y repeticiones con otras semillas. La contribución defendible es una evaluación interna reproducible; no una confirmación de supernovas ni una validación del flujo completo de alertas.',
 'README.md; documentacion/articulo.md; Liu et al. §2 sobre sesgos. Resultados de una semilla, sin ablaciones ni validación externa.');
text(s,'Pipeline completo y reproducible',56,173,1168,45,34,C.blue,true);
text(s,'Auditoría → ViT → métricas → inferencia visual desde FITS',56,237,1168,55,29);
rect(s,56,343,1168,2,'#D2DFE7');
text(s,'Límite principal',56,386,500,40,26,C.orange,true);
text(s,'Clases con distintas fechas y campos de adquisición',56,439,1168,55,31);
text(s,'Siguiente evidencia: otras semillas, ablaciones, calibración\ny evaluación externa con revisión astronómica',56,536,1168,90,28);

await fs.writeFile(path.join(OUT,'guion_presentacion.md'), notes.map(n=>`## ${n.number}. ${n.title} (${n.seconds} s)\n\n${n.narration}\n\nFuentes: ${n.source}`).join('\n\n'));
for(let i=0;i<pres.slides.items.length;i++) {
  const png=await pres.export({slide:pres.slides.items[i],format:'png',scale:1});
  await fs.writeFile(path.join(TMP,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
  console.log(`Diapositiva ${i+1}/10 renderizada`);
}
const candidate=path.join(TMP,'candidato.pptx');
await (await PresentationFile.exportPptx(pres)).save(candidate);
const finalPath=path.join(OUT,'defensa_ztf_vit_v2.pptx');
let finalized;
try {
finalized=await finalizePresentation({ workspaceDir:ROOT,candidatePath:candidate,
  finalPath,
  pythonExecutable:path.join(RUNTIME,'python/python.exe'),
  integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','3'],
  explicitTotalSlideCount:10, requiredNativeTableOwnerSlides:[3], requiredNativeChartOwnerSlides:[],
  fontPolicy:{basis:'design',families:['Arial']}, verifyArtifactToolImport:true,
  receiptPath:path.join(TMP,'validation.json') });
} catch(error) {
  // En Windows administrado no se permiten hard links. Esta alternativa se
  // usa exclusivamente si el finalizador ya terminó los controles y llegó a
  // fs.link de sus bytes validados. No captura errores de validación.
  if(error.code!=='EPERM' || error.syscall!=='link' || error.dest!==finalPath || !error.path.endsWith('.validated')) throw error;
  const bytes=await fs.readFile(candidate);
  const sha=buffer=>createHash('sha256').update(buffer).digest('hex');
  await fs.copyFile(candidate,finalPath,fsConstants.COPYFILE_EXCL);
  if(sha(bytes)!==sha(await fs.readFile(finalPath))) throw new Error('La copia final difiere del candidato');
  finalized={finalPath,sha256:sha(bytes),publication:'copy unchanged; atomic hard link unavailable',
    checks:'finalizer completed package, layout, fonts, chart and first-party-import checks before fs.link'};
  await fs.writeFile(path.join(TMP,'validation_copy_fallback.json'),JSON.stringify(finalized,null,2));
}
console.log('Presentación finalizada:',JSON.stringify(finalized));
