# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: proyecto.py)
# Qué hace: Punto de entrada CLI del proyecto. Recibe los 4 subcomandos
#           (preparar, entrenar, evaluar, inferir) y llama al módulo adecuado
#           dentro de ztf/.
# Clave para el profesor:
#   - No contiene lógica del modelo ni de datos; solo orquesta el flujo completo.
#   - Separa explícitamente preparación, entrenamiento, evaluación congelada e inferencia.
# ==============================================================================

"""Punto de entrada. Ejecute con el Python de .venv de tarea lara."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Proyecto final: ViT para tripletes astronómicos ZTF-NEWg')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('preparar', help='Auditar y crear particiones; conserva originales')
    for command in ('entrenar', 'evaluar'):
        p = sub.add_parser(command)
        p.add_argument('--run', default='vit_base_seed42')
        if command == 'entrenar':
            p.add_argument('--config', type=Path)
            p.add_argument('--epochs', type=int)
            p.add_argument('--resume', action='store_true')
    p = sub.add_parser('inferir')
    p.add_argument('--run', default='vit_base_seed42')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--fits', type=Path)
    source.add_argument('--npy', type=Path)
    p.add_argument('--row', type=int)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'preparar':
        from ztf.prepare import prepare
        prepare(ROOT)
    elif args.command == 'entrenar':
        from ztf.train import train
        train(ROOT, args.run, args.config, args.epochs, args.resume)
    elif args.command == 'evaluar':
        from ztf.evaluate import evaluate
        evaluate(ROOT, args.run)
    else:
        from ztf.infer import infer
        infer(ROOT/'experimentos'/args.run, args.output, args.fits, args.row, args.npy)


if __name__ == '__main__':
    main()
