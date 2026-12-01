// La finalización de Artifact Tool llegó a la publicación pero Windows rechazó
// el hard link. Verifica los bytes y copia el candidato validado sin sobrescribir.
import fs from 'node:fs/promises';
import { constants } from 'node:fs';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const candidate = path.join(root,'tmp/presentacion/candidato.pptx');
const destination = path.join(root,'documentacion/defensa_ztf_vit.pptx');
const bytes = await fs.readFile(candidate);
const hash = b => createHash('sha256').update(b).digest('hex');
await fs.copyFile(candidate,destination,constants.COPYFILE_EXCL);
if(hash(bytes)!==hash(await fs.readFile(destination))) throw new Error('La copia difiere del candidato');
await fs.writeFile(path.join(root,'tmp/presentacion/copy_receipt.json'),JSON.stringify({
  candidate, destination, sha256:hash(bytes), byteCount:bytes.length,
  method:'copy unchanged after finalizer validation; atomic hard link unavailable',
  validationBoundary:'finalizePresentation reached fs.link after package/layout/font/import/hash checks'
},null,2));
console.log('Presentación copiada sin cambios:',destination);
