# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: ztf/train.py)
# Qué hace: Entrena CompactViT con verificación de integridad del manifiesto,
#           checkpoints reanudables, registro de métricas y trazabilidad.
# Clave para el profesor:
#   - load_manifest() verifica el SHA-256 contra COMPLETE y ausencia de fuga.
#   - Usa BCEWithLogitsLoss con pos_weight = n_bogus / n_real (~2.3192) de train.
#   - AdamW (lr=3e-4, wd=0.01), warmup 3 épocas + coseno hasta 5%, grad clip 1.0,
#     AMP en CUDA. Máx 30 épocas y parada temprana tras 7 sin mejora en val_ap.
#   - Guarda best.pt (mejor AP en validación), last.pt, provenance.json y curvas.
# ==============================================================================

import copy
import csv
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, accuracy_score
from .model import CompactViT
from .data import Triplets, augment_batch, PREPROCESS


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False


def load_manifest(root):
    root = Path(root)
    if not (root/'datos_preparados/COMPLETE').exists():
        raise ValueError('La preparación no ha terminado; ejecute preparar primero')
    path = root/'datos_preparados/manifest.csv'
    expected = (root/'datos_preparados/COMPLETE').read_text().strip()
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('El manifiesto cambió después de la auditoría')
    frame = pd.read_csv(path, keep_default_na=False)
    if frame.groupby('group')['split'].nunique().max() != 1:
        raise ValueError('Hay fuga de grupos entre particiones')
    return frame


def make_loader(root, frame, split, cfg, shuffle=False):
    dataset = Triplets(root, frame, split)
    generator = torch.Generator().manual_seed(cfg['seed'])
    return DataLoader(dataset, batch_size=cfg['training']['batch_size'], shuffle=shuffle,
                      num_workers=cfg['training']['workers'], pin_memory=torch.cuda.is_available(),
                      generator=generator, persistent_workers=cfg['training']['workers'] > 0)


def run_epoch(model, loader, criterion, device, cfg, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_total, ys, scores, ids_all = 0., [], [], []
    with torch.set_grad_enabled(training):
        for x, y, ids in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training and cfg['training']['augmentation']:
                x = augment_batch(x)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cfg['training']['amp'] and device.type == 'cuda'):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Pérdida no finita; se interrumpe sin guardar resultados engañosos')
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg['training']['gradient_clip'])
                scaler.step(optimizer)
                scaler.update()
            loss_total += float(loss.detach())*len(y)
            ys.extend(y.detach().cpu().numpy())
            scores.extend(torch.sigmoid(logits.detach().float()).cpu().numpy())
            ids_all.extend(ids.numpy())
    return {'loss': loss_total/len(ys), 'ap': float(average_precision_score(ys, scores)),
            'accuracy_at_05': float(accuracy_score(ys, np.array(scores) >= .5))}, np.array(ys), np.array(scores), np.array(ids_all)


def plot_history(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history = pd.read_csv(Path(run)/'history.csv')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, metric, title in zip(axes, ('loss', 'ap', 'accuracy_at_05'), ('BCE ponderada', 'Average Precision', 'Accuracy (umbral 0.5)')):
        for split, label in (('train', 'Entrenamiento'), ('val', 'Validación')):
            ax.plot(history.epoch, history[f'{split}_{metric}'], label=label)
        ax.set(xlabel='Época', title=title)
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(Path(run)/'curvas.png', dpi=160)
    plt.close(fig)


def train(root, run_name, config_path=None, epochs=None, resume=False):
    root = Path(root)
    cfg = json.loads(Path(config_path or root/'config.json').read_text(encoding='utf-8'))
    if epochs:
        cfg['training']['epochs'] = epochs
    cfg = copy.deepcopy(cfg)
    seed_everything(cfg['seed'])
    frame = load_manifest(root)
    run = root/'experimentos'/run_name
    if run.exists() and not resume:
        raise FileExistsError(f'El experimento {run_name} ya existe; use otro nombre o --resume')
    if resume and not (run/'last.pt').exists():
        raise FileNotFoundError('No existe checkpoint para reanudar')
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CompactViT(**cfg['model']).to(device)
    counts = frame[frame.split == 'train'].label.value_counts()
    weight = float(counts[0]/counts[1]) if cfg['training']['pos_weight'] else 1.
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['training']['lr'], weight_decay=cfg['training']['weight_decay'])
    total_epochs, warmup = cfg['training']['epochs'], min(cfg['training']['warmup_epochs'], cfg['training']['epochs'])
    def rate(epoch):
        if epoch < warmup:
            return (epoch+1)/warmup
        return .05+.95*.5*(1+math.cos(math.pi*(epoch-warmup)/max(total_epochs-warmup, 1)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['training']['amp'] and device.type == 'cuda')
    train_loader = make_loader(root, frame, 'train', cfg, True)
    val_loader = make_loader(root, frame, 'val', cfg)
    start_epoch, best_ap, stale, history = 0, -1., 0, []
    if resume:
        checkpoint = torch.load(run/'last.pt', map_location=device, weights_only=False)
        if checkpoint['config'] != cfg:
            raise ValueError('Reanudar exige la misma configuración; no modifique épocas ni hiperparámetros')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch, best_ap, stale = checkpoint['epoch']+1, checkpoint['best_ap'], checkpoint['stale']
        history = pd.read_csv(run/'history.csv').to_dict('records')
        random.setstate(checkpoint['python_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint['cuda_rng']])
        train_loader.generator.set_state(checkpoint['loader_rng'].cpu())
    provenance = {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
        'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
        'parameters': sum(p.numel() for p in model.parameters()), 'pos_weight': weight,
        'manifest_sha256': (root/'datos_preparados/COMPLETE').read_text().strip(),
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'ztf').glob('*.py'))},
        'determinism': 'Semillas fijadas; kernels CUDA/AMP pueden no ser bit a bit deterministas.',
        'preprocess': PREPROCESS, 'config': cfg}
    (run/'provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Dispositivo: {provenance["device"]}; parámetros: {provenance["parameters"]:,}; peso positivo: {weight:.4f}', flush=True)
    for epoch in range(start_epoch, total_epochs):
        started = time.perf_counter()
        train_result, *_ = run_epoch(model, train_loader, criterion, device, cfg, optimizer, scaler)
        val_result, *_ = run_epoch(model, val_loader, criterion, device, cfg)
        row = {'epoch': epoch+1, 'lr': optimizer.param_groups[0]['lr'], 'seconds': time.perf_counter()-started,
               **{f'train_{k}': v for k, v in train_result.items()}, **{f'val_{k}': v for k, v in val_result.items()}}
        history.append(row)
        improved = val_result['ap'] > best_ap+1e-5
        stale = 0 if improved else stale+1
        if improved:
            best_ap = val_result['ap']
        scheduler.step()
        checkpoint = {'model': model.state_dict(), 'model_config': model.config, 'config': cfg,
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
            'epoch': epoch, 'best_ap': best_ap, 'stale': stale, 'preprocess': PREPROCESS,
            'manifest_sha256': provenance['manifest_sha256'], 'python_rng': random.getstate(),
            'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
            'loader_rng': train_loader.generator.get_state()}
        for name in (['last.pt', 'best.pt'] if improved else ['last.pt']):
            torch.save(checkpoint, run/(name+'.tmp'))
            (run/(name+'.tmp')).replace(run/name)
        pd.DataFrame(history).to_csv(run/'history.csv', index=False)
        plot_history(run)
        print(f'Época {epoch+1:02}/{total_epochs} | train loss {train_result["loss"]:.4f} AP {train_result["ap"]:.4f} | val loss {val_result["loss"]:.4f} AP {val_result["ap"]:.4f} | {row["seconds"]:.1f} s', flush=True)
        if stale >= cfg['training']['patience']:
            print('Parada temprana: sin mejora suficiente de AP de validación.', flush=True)
            break
    result = {'status': 'complete', 'epochs_completed': len(history), 'best_validation_ap': best_ap,
              'test_evaluated': False, 'total_epoch_seconds': sum(row['seconds'] for row in history)}
    (run/'training_complete.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return run
