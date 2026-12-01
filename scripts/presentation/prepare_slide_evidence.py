"""Extrae píxeles científicos y datos congelados para la presentación editable."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

PROJECT = Path(__file__).resolve().parents[2]
RUN = PROJECT / "experimentos/vit_base_seed42"
OUT = PROJECT / "documentacion/presentacion_final"
ASSETS = OUT / "assets"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RUN / "evaluacion/metrics.json").read_text(encoding="utf-8"))
    history = pd.read_csv(RUN / "history.csv")
    predictions = pd.read_csv(RUN / "evaluacion/test_predictions.csv")
    manifest = pd.read_csv(PROJECT / "datos_preparados/manifest.csv", keep_default_na=False)
    cfg = json.loads((PROJECT / "config.json").read_text())
    provenance = json.loads((RUN / "provenance.json").read_text(encoding="utf-8"))
    audit = json.loads((PROJECT / "auditoria/resumen.json").read_text(encoding="utf-8"))
    threshold = metrics["selection"]["threshold"]
    labels, scores = predictions.label, predictions.score
    classifications = scores >= threshold
    assert confusion_matrix(labels, classifications, labels=[0, 1]).tolist() == metrics["confusion_matrix"]
    assert abs(average_precision_score(labels, scores) - metrics["average_precision"]) < 2e-7
    assert abs(f1_score(labels, classifications) - metrics["f1"]) < 2e-7
    assert len(history) == 30
    assert int(history.loc[history.val_ap.idxmax(), "epoch"]) == 23
    cache = np.load(PROJECT / "datos_preparados/images.npy", mmap_mode="r")
    assert cache.shape == (43000, 3, 63, 63)
    assert cache.dtype == np.float16

    correct = predictions[predictions.correct]
    good = pd.concat([correct[correct.label == c].sample(2, random_state=42) for c in (0, 1)])
    wrong = predictions[~predictions.correct].copy()
    wrong["confidence"] = np.where(wrong.label == 0, wrong.score, 1 - wrong.score)
    wrong = wrong.sort_values("confidence", ascending=False)
    bad = pd.concat([wrong[wrong.label == c].head(1) for c in (0, 1)])
    assert good.sample_id.tolist() == [3417, 26867, 38288, 30656]
    assert bad.sample_id.tolist() == [18434, 36215]
    cover = manifest[(manifest.split == "train") & (manifest.label == 1)].iloc[0]

    def sample(record):
        sample_id = int(record.sample_id)
        paths = []
        for ch in range(3):
            pixels = cache[sample_id, ch].astype("f4")
            v = max(float(np.percentile(np.abs(pixels), 99.5)), 0.01)
            displayed = np.clip((pixels + v) / (2 * v), 0, 1)
            rgba = colormaps["gray" if ch < 2 else "RdBu_r"](displayed, bytes=True)
            # origin='lower', igual a las figuras científicas del artículo.
            rgb = np.flipud(rgba[:, :, :3]).copy()
            image = Image.fromarray(rgb).resize((378, 378), Image.Resampling.NEAREST)
            target = ASSETS / f"sample_{sample_id}_ch{ch}.png"
            image.save(target)
            paths.append(str(target.relative_to(OUT)).replace("\\", "/"))
        return {
            "id": sample_id, "label": int(record.label),
            "prediction": int(record.prediction) if hasattr(record, "prediction") else None,
            "score": float(record.score) if hasattr(record, "score") else None,
            "split": str(record.split), "source": str(record.source),
            "row": int(record.row), "images": paths,
        }

    evidence_paths = [
        RUN / "history.csv", RUN / "evaluacion/metrics.json",
        RUN / "evaluacion/test_predictions.csv", RUN / "selection.json",
        PROJECT / "config.json", PROJECT / "datos_preparados/images.npy",
        RUN / "best.pt", RUN / "last.pt",
    ]
    payload = {
        "metrics": metrics, "history": history.to_dict(orient="records"), "config": cfg,
        "provenance": provenance, "audit": audit,
        "cover": sample(cover), "correct": [sample(r) for r in good.itertuples()],
        "failures": [sample(r) for r in bad.itertuples()],
        "visualization": "Percentil 99.5 de |x| por canal, límites simétricos. Cero en el centro de la escala. Diferencia rojo positivo/azul negativo. Ampliación nearest-neighbor.",
        "source_hashes": {str(p.relative_to(PROJECT)): sha256(p) for p in evidence_paths},
    }
    (OUT / "evidence.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Datos guardados y métricas verificadas. Aciertos:", good.sample_id.tolist())
    print("Fallos:", bad.sample_id.tolist(), "| ejemplo de entrenamiento:", int(cover.sample_id))
    print("Destino:", OUT)


if __name__ == "__main__":
    main()
