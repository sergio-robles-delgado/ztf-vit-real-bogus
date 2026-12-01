# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: ztf/evaluate.py)
# Qué hace: Fija el umbral de decisión únicamente en validación y abre el conjunto
#           de prueba una sola vez (evaluación congelada).
# Clave para el profesor:
#   - choose_threshold() elige en validación el umbral que maximiza F1 (0.907804
#     en vit_base_seed42) y lo guarda en selection.json antes de tocar test.
#   - Reporta AP (sklearn, no trapezoidal), F1, precision, recall, accuracy, MCC,
#     ROC-AUC, matriz de confusión y bootstrap por grupo conectado (300 remuestras).
#   - Calcula el diagnóstico heurístico central_residual (apertura 7x7 central
#     en el canal difference) y guarda figuras de aciertos y fallos.
# ==============================================================================

"""Selección de umbral exclusivamente en validación y evaluación final congelada."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, precision_recall_curve,
    precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, confusion_matrix)
from .model import CompactViT
from .train import seed_everything, load_manifest, make_loader, run_epoch
from .data import PREPROCESS
from .prepare import plot_triplets


def load_model(checkpoint_path, device):
    # Solo cargar checkpoints locales de confianza: torch.load utiliza pickle.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint['preprocess'] != PREPROCESS:
        raise ValueError('El checkpoint usa otro preprocesamiento')
    model = CompactViT(**checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, checkpoint


def choose_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1], 1e-12)
    # Ante empate numérico: primer umbral (más bajo), favoreciendo recall.
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def metrics(y, scores, threshold):
    predictions = scores >= threshold
    return {'average_precision': float(average_precision_score(y, scores)),
        'accuracy': float(accuracy_score(y, predictions)),
        'precision': float(precision_score(y, predictions, zero_division=0)),
        'recall': float(recall_score(y, predictions, zero_division=0)),
        'f1': float(f1_score(y, predictions, zero_division=0)),
        'mcc': float(matthews_corrcoef(y, predictions)), 'roc_auc': float(roc_auc_score(y, scores)),
        'confusion_matrix': confusion_matrix(y, predictions, labels=[0, 1]).tolist()}


def group_bootstrap(frame, threshold, repeats=300, seed=42):
    rng = np.random.default_rng(seed)
    group_ids = [np.array(v) for v in frame.groupby('group').indices.values()]
    y, scores = frame.label.to_numpy(), frame.score.to_numpy()
    results = []
    for _ in range(repeats):
        ids = np.concatenate([group_ids[i] for i in rng.integers(len(group_ids), size=len(group_ids))])
        if len(np.unique(y[ids])) < 2:
            continue
        results.append((average_precision_score(y[ids], scores[ids]),
            f1_score(y[ids], scores[ids] >= threshold, zero_division=0)))
    q = np.percentile(results, [2.5, 97.5], axis=0)
    return {'method': 'percentile bootstrap by connected group, model and threshold fixed',
        'repeats': repeats, 'seed': seed, 'average_precision_95ci': q[:, 0].tolist(), 'f1_95ci': q[:, 1].tolist()}


def plot_metrics(predictions, result, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cm = np.array(result['confusion_matrix'])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(cm, cmap='Blues')
    for row in range(2):
        for col in range(2):
            axes[0].text(col, row, str(cm[row, col]), ha='center', va='center',
                         color='white' if cm[row, col] > cm.max()/2 else 'black', fontsize=15)
    axes[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Bogus', 'Real'], yticklabels=['Bogus', 'Real'],
                xlabel='Predicción', ylabel='Etiqueta del dataset', title='Prueba: matriz de confusión')
    p, r, _ = precision_recall_curve(predictions.label, predictions.score)
    axes[1].plot(r, p, label=f'AP = {result["average_precision"]:.4f}')
    axes[1].axhline(predictions.label.mean(), ls='--', color='gray', label='Prevalencia positiva')
    axes[1].scatter([result['recall']], [result['precision']], c='#d35400', label='Umbral de validación')
    axes[1].set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.02), title='Prueba: curva precision–recall')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def qualitative(root, predictions, destination, seed):
    cache = np.load(Path(root)/'datos_preparados/images.npy', mmap_mode='r')
    correct = predictions[predictions.correct]
    selected = pd.concat([correct[correct.label == c].sample(n=min(2, sum(correct.label == c)), random_state=seed)
                          for c in (0, 1)])
    names = [f'ID {r.sample_id}\ny={r.label}, s={r.score:.3f}' for r in selected.itertuples()]
    if len(selected):
        plot_triplets(cache[selected.sample_id.to_numpy()], selected.label, destination/'aciertos.png', names)
    wrong = predictions[~predictions.correct].copy()
    wrong['error_confidence'] = np.where(wrong.label == 0, wrong.score, 1-wrong.score)
    wrong = wrong.sort_values('error_confidence', ascending=False)
    wrong.to_csv(destination/'fallos.csv', index=False)
    # Un FP y un FN, si existen; se documenta el criterio de selección.
    selected = pd.concat([wrong[wrong.label == c].head(1) for c in (0, 1)])
    if len(selected):
        names = [f'ID {r.sample_id}\ny={r.label}, pred={r.prediction}\ns={r.score:.3f}' for r in selected.itertuples()]
        plot_triplets(cache[selected.sample_id.to_numpy()], selected.label, destination/'fallos.png', names)
    (destination/'criterio_ejemplos.txt').write_text(
        'Aciertos: dos por clase, muestreo aleatorio fijo sin elegir los más fáciles.\n'
        'Fallos: el FP y FN de mayor confianza, cuando existen. Los ejemplos no se usan para reajustar.\n'
        'La etiqueta es la del dataset; no es una confirmación astronómica independiente.\n', encoding='utf-8')


def evaluate(root, run_name):
    root = Path(root)
    run = root/'experimentos'/run_name
    if not (run/'training_complete.json').exists():
        raise ValueError('Se exige finalizar el entrenamiento antes de abrir prueba')
    destination = run/'evaluacion'
    if destination.exists():
        raise FileExistsError('Esta evaluación ya se inició. Se conserva; no se reajusta con el test.')
    frame = load_manifest(root)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_model(run/'best.pt', device)
    if checkpoint['manifest_sha256'] != (root/'datos_preparados/COMPLETE').read_text().strip():
        raise ValueError('El checkpoint no corresponde a estas particiones')
    cfg = checkpoint['config']
    seed_everything(cfg['seed'])
    counts = frame[frame.split == 'train'].label.value_counts()
    weight = float(counts[0]/counts[1]) if cfg['training']['pos_weight'] else 1.
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    _, y_val, s_val, ids_val = run_epoch(model, make_loader(root, frame, 'val', cfg), criterion, device, cfg)
    threshold, val_f1 = choose_threshold(y_val, s_val)
    selection = {'threshold': threshold, 'criterion': 'max F1 exclusively on validation',
                 'validation_f1': val_f1, 'checkpoint_epoch': checkpoint['epoch']+1,
                 'checkpoint_validation_ap': checkpoint['best_ap']}
    (run/'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    # Diagnóstico sencillo predefinido antes de mirar prueba: residual firmado
    # en una apertura central de 7x7. No usa una segunda arquitectura neuronal.
    cache = np.load(root/'datos_preparados/images.npy', mmap_mode='r')
    val_central = np.array([cache[int(i), 2, 28:35, 28:35].astype('f4').mean() for i in ids_val])
    central_threshold, central_val_f1 = choose_threshold(y_val, val_central)
    baseline_selection = {'definition': 'mean normalized signed difference in central 7x7 aperture',
                          'threshold': central_threshold, 'validation_f1': central_val_f1}
    (run/'baseline_selection.json').write_text(json.dumps(baseline_selection, indent=2), encoding='utf-8')
    destination.mkdir()
    pd.DataFrame({'sample_id': ids_val, 'label': y_val.astype(int), 'score': s_val}).to_csv(destination/'validation_predictions.csv', index=False)
    print(f'Umbral congelado de validación: {threshold:.6f}; ahora se evalúa prueba.', flush=True)
    timing, y, scores, ids = run_epoch(model, make_loader(root, frame, 'test', cfg), criterion, device, cfg)
    predictions = pd.DataFrame({'sample_id': ids, 'score': scores, 'prediction': (scores >= threshold).astype(int)})
    predictions = predictions.merge(frame, on='sample_id', validate='one_to_one')
    predictions['correct'] = predictions.prediction == predictions.label
    predictions.to_csv(destination/'test_predictions.csv', index=False)
    central_scores = np.array([cache[int(i), 2, 28:35, 28:35].astype('f4').mean() for i in ids])
    result = {'experiment': run_name, 'selection': selection, 'test_n': len(y), 'test_loss': timing['loss'],
              'evaluation_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              **metrics(y, scores, threshold), 'uncertainty': group_bootstrap(predictions, threshold),
              'baselines': {'always_bogus_accuracy': float(np.mean(y == 0)), 'random_ranking_AP_reference': float(np.mean(y)),
                            'central_residual': {'selection': baseline_selection, **metrics(y, central_scores, central_threshold)}},
              'metric_definition': 'AP = sum_n (R_n-R_(n-1))*P_n (sklearn average_precision_score); no interpolación trapezoidal.',
              'score_caveat': 'sigmoid del logit entrenado con BCE ponderada; puntuación no calibrada como probabilidad astronómica.',
              'scope': 'Clasificación interna ZTF-NEWg por grupos; no valida otras bandas, telescopios ni flujo de alertas.'}
    (destination/'metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    plot_metrics(predictions, result, destination/'metricas.png')
    qualitative(root, predictions, destination, cfg['seed'])
    status_path = run/'training_complete.json'
    status = json.loads(status_path.read_text())
    status['test_evaluated'] = True
    status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('test_n', 'average_precision', 'precision', 'recall', 'f1', 'confusion_matrix')}, indent=2), flush=True)
    return result
