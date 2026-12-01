"""Audita resultados congelados y genera figuras; nunca entrena ni evalúa el modelo.

Usa únicamente lecturas del proyecto original. Todas las salidas se escriben
en la raíz del entregable o en sus carpetas auxiliares, con nombres diferentes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "proyecto final"
RUN = PROJECT / "experimentos" / "vit_base_seed42"
AUDIT = ROOT / "auditoria_articulo_ztf_vit.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def protected_files() -> list[Path]:
    folders = (
        "datos_preparados", "experimentos", "auditoria", "ztf",
        "zg-20261116T175039Z-1-001",
    )
    paths = [p for name in folders for p in (PROJECT / name).rglob("*") if p.is_file()]
    paths += [PROJECT / name for name in ("config.json", "proyecto.py", "requirements.lock.txt")]
    return sorted(paths)


def snapshot() -> dict:
    return {
        str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": digest(p)}
        for p in protected_files()
    }


def check_results() -> dict:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score, average_precision_score, confusion_matrix, f1_score,
        matthews_corrcoef, precision_recall_curve, precision_score, recall_score,
        roc_auc_score,
    )

    saved = json.loads((RUN / "evaluacion/metrics.json").read_text(encoding="utf-8"))
    selected = json.loads((RUN / "selection.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(RUN / "evaluacion/test_predictions.csv")
    val = pd.read_csv(RUN / "evaluacion/validation_predictions.csv")
    manifest = pd.read_csv(PROJECT / "datos_preparados/manifest.csv", keep_default_na=False)
    history = pd.read_csv(RUN / "history.csv")
    checks = {}

    def metrics(y, s, threshold):
        yp = s >= threshold
        return {
            "average_precision": float(average_precision_score(y, s)),
            "accuracy": float(accuracy_score(y, yp)),
            "precision": float(precision_score(y, yp)),
            "recall": float(recall_score(y, yp)),
            "f1": float(f1_score(y, yp)),
            "mcc": float(matthews_corrcoef(y, yp)),
            "roc_auc": float(roc_auc_score(y, s)),
            "confusion_matrix": confusion_matrix(y, yp, labels=[0, 1]).tolist(),
        }

    def compare(name, actual, expected, tolerance=2e-7):
        ok = bool(np.allclose(actual, expected, rtol=0, atol=tolerance))
        checks[name] = {"ok": ok, "actual": actual, "saved": expected}
        if not ok:
            raise AssertionError(f"Discrepancia en {name}: {actual} != {expected}")

    def best_threshold(frame):
        p, r, ts = precision_recall_curve(frame.label, frame.score)
        fs = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
        i = int(np.argmax(fs))
        return float(ts[i]), float(fs[i])

    compare("n_test", len(pred), saved["test_n"], 0)
    compare("saved_prediction", pred.prediction.tolist(),
            (pred.score.to_numpy() >= selected["threshold"]).astype(int).tolist(), 0)
    current = metrics(pred.label, pred.score, selected["threshold"])
    for key, value in current.items():
        compare("vit_" + key, value, saved[key])
    threshold, vf1 = best_threshold(val)
    compare("validation_threshold", threshold, selected["threshold"])
    compare("validation_f1", vf1, selected["validation_f1"])
    compare("checkpoint_epoch", int(history.iloc[history.val_ap.argmax()].epoch),
            selected["checkpoint_epoch"], 0)
    compare("checkpoint_ap", float(history.val_ap.max()), selected["checkpoint_validation_ap"])
    compare("elapsed_seconds", float(history.seconds.sum()),
            json.loads((RUN / "training_complete.json").read_text())["total_epoch_seconds"])
    compare("manifest_hash", 1 if digest(PROJECT / "datos_preparados/manifest.csv") ==
            json.loads((RUN / "provenance.json").read_text())["manifest_sha256"] else 0, 1, 0)

    cache = np.load(PROJECT / "datos_preparados/images.npy", mmap_mode="r")
    assert cache.shape == (43000, 3, 63, 63)
    assert str(cache.dtype) == "float16"
    b = saved["baselines"]["central_residual"]
    central = np.array([cache[int(i), 2, 28:35, 28:35].astype("f4").mean() for i in pred.sample_id])
    for key, value in metrics(pred.label, central, b["selection"]["threshold"]).items():
        compare("central_" + key, value, b[key])
    cp = pd.DataFrame({"label": val.label, "score": [cache[int(i), 2, 28:35, 28:35].astype("f4").mean() for i in val.sample_id]})
    bt, bf1 = best_threshold(cp)
    compare("central_validation_threshold", bt, b["selection"]["threshold"])
    compare("central_validation_f1", bf1, b["selection"]["validation_f1"])

    # Bootstrap independiente a partir de predicciones congeladas; conserva el
    # orden de grupos y la semilla del procedimiento original.
    rng = np.random.default_rng(42)
    ids_by_group = [np.array(v) for v in pred.groupby("group").indices.values()]
    y, s = pred.label.to_numpy(), pred.score.to_numpy()
    estimates = []
    for _ in range(300):
        ix = np.concatenate([ids_by_group[i] for i in rng.integers(len(ids_by_group), size=len(ids_by_group))])
        if len(np.unique(y[ix])) == 2:
            estimates.append((average_precision_score(y[ix], s[ix]),
                              f1_score(y[ix], s[ix] >= selected["threshold"])))
    ci = np.percentile(estimates, [2.5, 97.5], axis=0)
    compare("AP_95ci", ci[:, 0].tolist(), saved["uncertainty"]["average_precision_95ci"])
    compare("F1_95ci", ci[:, 1].tolist(), saved["uncertainty"]["f1_95ci"])
    compare("split_overlap_groups", int(manifest.groupby("group").split.nunique().max()), 1, 0)
    counts = pd.crosstab(manifest.split, manifest.label)
    expected = {"train": [21163, 9125], "val": [4539, 1934], "test": [4298, 1941]}
    for split, values in expected.items():
        compare("split_" + split, counts.loc[split].tolist(), values, 0)
    assert set(pred.sample_id) == set(manifest.loc[manifest.split == "test", "sample_id"])
    return {"checks": checks, "metrics_recomputed": current,
            "test_groups": int(pred.group.nunique()), "epochs": len(history),
            "notes": "Verificación desde CSV/caché congelados. No se cargan pesos ni se ejecuta entrenamiento, inferencia o evaluación original."}


def make_figures() -> dict:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from sklearn.metrics import precision_recall_curve

    plt.rcParams.update({"font.family": "serif", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
    history = pd.read_csv(RUN / "history.csv")
    pred = pd.read_csv(RUN / "evaluacion/test_predictions.csv")
    m = json.loads((RUN / "evaluacion/metrics.json").read_text(encoding="utf-8"))
    cache = np.load(PROJECT / "datos_preparados/images.npy", mmap_mode="r")
    blue, orange = "#24638b", "#b55b20"
    files = []

    def save(fig, stem):
        for ext in ("pdf", "png"):
            path = ROOT / (stem + "." + ext)
            fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
            files.append(path.name)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 1.75))
    ax.set(xlim=(0, 10), ylim=(0, 2.5)); ax.axis("off")
    boxes = [(0, 1.1, 1.65, "Triplete\n3 × 63 × 63"),
             (2.0, 1.1, 1.9, "81 parches 7 × 7\nProyección a 96"),
             (4.25, 1.1, 1.9, "CLS + posición\n82 tokens × 96"),
             (6.5, 1.1, 1.9, "4 bloques\n4 cabezas"),
             (8.75, 1.1, 1.2, "LN + CLS\nLogit")]
    for x, y, w, label in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, .85, boxstyle="round,pad=0.02", facecolor="#eef3f6", edgecolor=blue, linewidth=.8))
        ax.text(x+w/2, y+.425, label, ha="center", va="center", fontsize=9)
    for a, b in zip(boxes, boxes[1:]):
        ax.add_patch(FancyArrowPatch((a[0]+a[2]+.03, 1.52),(b[0]-.04,1.52),arrowstyle="-|>",mutation_scale=9,lw=.8,color=blue))
    ax.text(5, .55, "Cada bloque: LN → atención → residual; LN → MLP (96 → 288 → 96) → residual", ha="center", fontsize=9)
    ax.text(5, .13, "395 713 parámetros · entrenamiento desde cero · dropout 0.1", ha="center", fontsize=9)
    fig.tight_layout(pad=.25)
    save(fig, "fig_ztf_01_arquitectura")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.45), layout="constrained")
    for ax, key, title in zip(axes, ("loss", "ap"), ("(a) Pérdida BCE ponderada", "(b) Average Precision")):
        ax.plot(history.epoch, history["train_"+key], color=blue, label="Entrenamiento", lw=1.2)
        ax.plot(history.epoch, history["val_"+key], color=orange, label="Validación", lw=1.2)
        ax.axvline(23, ls="--", lw=.8, color=".4")
        ax.set(xlabel="Época", title=title, xlim=(1,30))
        ax.grid(alpha=.2, lw=.5)
    axes[0].set_ylabel("BCE ponderada")
    axes[0].legend(frameon=False)
    axes[1].set_ylabel("AP")
    axes[1].set_ylim(.87, 1.005)
    axes[1].annotate("Época elegida: 23", xy=(23,.999), xytext=(8,.94), fontsize=8, arrowprops={"arrowstyle":"->", "lw":.6})
    save(fig, "fig_ztf_02_entrenamiento")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), layout="constrained", gridspec_kw={"width_ratios":[1,1.2]})
    cm = np.array(m["confusion_matrix"])
    axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            axes[0].text(j,i,f"{cm[i,j]:,}".replace(","," "),ha="center",va="center",fontsize=12,color="white" if cm[i,j]>cm.max()/2 else "black")
    axes[0].set(xticks=[0,1],yticks=[0,1],xticklabels=["Bogus","Real"],yticklabels=["Bogus","Real"],xlabel="Predicción",ylabel="Etiqueta del conjunto",title="(a) Matriz de confusión")
    central = np.array([cache[int(i),2,28:35,28:35].astype("f4").mean() for i in pred.sample_id])
    for scores, color, label in [(pred.score,blue,f"ViT: AP = {m['average_precision']:.4f}"), (central,orange,f"Residual: AP = {m['baselines']['central_residual']['average_precision']:.4f}")]:
        p,r,_ = precision_recall_curve(pred.label,scores)
        axes[1].step(r,p,where="post",color=color,lw=1.15,label=label)
    axes[1].axhline(pred.label.mean(),color=".45",ls=":",lw=.9,label="Prevalencia = 0.3111")
    axes[1].scatter([m["recall"]],[m["precision"]],s=18,c=blue,zorder=3)
    axes[1].set(xlim=(0,1.01),ylim=(0,1.03),xlabel="Recall",ylabel="Precision",title="(b) Curvas precision–recall")
    axes[1].legend(loc="lower left",frameon=False)
    axes[1].grid(alpha=.2,lw=.5)
    save(fig,"fig_ztf_03_evaluacion")

    correct = pred[pred.correct]
    good = pd.concat([correct[correct.label==c].sample(2,random_state=42) for c in (0,1)])
    wrong = pred[~pred.correct].copy()
    wrong["confidence"] = np.where(wrong.label==0,wrong.score,1-wrong.score)
    wrong = wrong.sort_values("confidence",ascending=False)
    bad = pd.concat([wrong[wrong.label==c].head(1) for c in (0,1)])

    def triplets(rows, stem, cols):
        records = list(rows.itertuples())
        nr = (len(records)+cols-1)//cols
        fig = plt.figure(figsize=(6.8, 1.65*nr))
        outer = fig.add_gridspec(nr,cols,hspace=.4,wspace=.16)
        for k, row in enumerate(records):
            nested = outer[k//cols,k%cols].subgridspec(1,3,wspace=.025)
            x = cache[int(row.sample_id)].astype("f4")
            for ch,name in enumerate(("Science","Reference","Difference")):
                ax = fig.add_subplot(nested[0,ch])
                v = max(float(np.percentile(np.abs(x[ch]),99.5)),.01)
                ax.imshow(x[ch],cmap="gray" if ch<2 else "RdBu_r",vmin=-v,vmax=v,origin="lower",interpolation="nearest")
                ax.set_title(name,fontsize=8,pad=3)
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values(): spine.set_visible(False)
                if ch==1:
                    ax.text(.5,-.10,f"ID {row.sample_id}: y={row.label}, pred={row.prediction}, s={row.score:.4f}",ha="center",va="top",fontsize=8,transform=ax.transAxes)
        save(fig,stem)

    triplets(good,"fig_ztf_04_aciertos",2)
    triplets(bad,"fig_ztf_05_fallos",2)
    return {"files":files,"correct_ids":good.sample_id.tolist(),"failure_ids":bad.sample_id.tolist(),
            "display":"Entradas float16 congeladas; estiramiento simétrico por canal al percentil 99.5 del valor absoluto; difference usa colores de signo. Píxeles sin interpolación.",
            "sources":["history.csv","test_predictions.csv","metrics.json","datos_preparados/images.npy","config.json"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation",choices=("snapshot","verify","figures","integrity","pdf","package"))
    args = parser.parse_args()
    if args.operation == "package":
        import zipfile
        names = [
            "articulo_ztf_vit_rmf.tex", "referencias_ztf_vit.bib",
            "metricas_ztf_vit.tex", "rmf-d.cls", "rmfbib.sty",
            "verificar_articulo_ztf_vit.py", "compilar_articulo_ztf_vit.ps1",
            "LEEME_RMF.md", "INFORME_RMF.md", AUDIT.name,
            "tools/fontconfig-ztf.conf", "tools/TemplateRMF_oficial.tex",
        ]
        for stem in ("01_arquitectura", "02_entrenamiento", "03_evaluacion",
                     "04_aciertos", "05_fallos"):
            names.extend(f"fig_ztf_{stem}.{ext}" for ext in ("pdf", "png"))
        files = [ROOT / name for name in names]
        assert all(p.is_file() for p in files)
        manifest = {
            "primary_pdf": {"path": "articulo_ztf_vit_rmf.pdf",
                            "sha256": digest(ROOT / "articulo_ztf_vit_rmf.pdf"), "pages": 6},
            "source_files": {name: {"bytes": p.stat().st_size, "sha256": digest(p)}
                             for name, p in zip(names, files)},
            "other_generated_files": ["articulo_ztf_vit_rmf.aux", "articulo_ztf_vit_rmf.log",
                                      "articulo_ztf_vit_rmf.out", "inventario_entrega_ztf_vit.json",
                                      "fuentes_articulo_ztf_vit_rmf.zip"],
            "backup": "respaldo_manuscrito_20261116_pre_rmf",
            "local_tool_directories": ["tools/tectonic-0.17.0", "tools/tectonic-cache",
                                        "tools/pdf-python", "tools/uv-cache", "tools/fontconfig-cache"],
            "rendered_pages": [f"tmp/pdfs/ztf_rmf/pagina-{i}.png" for i in range(1, 7)],
            "scope": "Ningún archivo del proyecto experimental original fue editado.",
        }
        mp = ROOT / "inventario_entrega_ztf_vit.json"
        mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        destination = ROOT / "fuentes_articulo_ztf_vit_rmf.zip"
        with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files + [mp]:
                archive.write(path, path.relative_to(ROOT))
        with zipfile.ZipFile(destination) as archive:
            assert archive.testzip() is None
            for path in files + [mp]:
                assert archive.read(path.relative_to(ROOT).as_posix()) == path.read_bytes()
        print("package OK:", destination.name, "| archivos:", len(files) + 1)
        return
    if args.operation == "snapshot":
        if AUDIT.exists():
            raise FileExistsError("Se conserva la auditoría previa; no reemplazar la línea base.")
        data = {"protected_before":snapshot()}
    else:
        data = json.loads(AUDIT.read_text(encoding="utf-8"))
        if args.operation == "verify":
            data["results"] = check_results()
            saved = json.loads((RUN / "evaluacion/metrics.json").read_text(encoding="utf-8"))
            baseline = saved["baselines"]["central_residual"]
            macros = {"Threshold": f"{saved['selection']['threshold']:.6f}"}
            for prefix, source in (("ViT", saved), ("Central", baseline)):
                for key, name in (("average_precision", "AP"), ("accuracy", "Accuracy"),
                                  ("precision", "Precision"), ("recall", "Recall"), ("f1", "Fone")):
                    macros[prefix + name] = f"{source[key] * 100:.2f}"
                for key, name in (("mcc", "MCC"), ("roc_auc", "AUC")):
                    macros[prefix + name] = f"{source[key]:.4f}"
            for key, name in (("average_precision_95ci", "AP"), ("f1_95ci", "Fone")):
                macros[name + "Lower"] = f"{saved['uncertainty'][key][0]:.4f}"
                macros[name + "Upper"] = f"{saved['uncertainty'][key][1]:.4f}"
            (ROOT / "metricas_ztf_vit.tex").write_text(
                "% Generado desde resultados congelados tras verificación independiente.\n" +
                "\n".join(r"\newcommand{\Metric" + name + "}{" + value + "}" for name, value in macros.items()) + "\n",
                encoding="utf-8")
        elif args.operation == "figures":
            data["figures"] = make_figures()
        elif args.operation == "pdf":
            sys.path.insert(0, str(ROOT / "tools/pdf-python"))
            import pymupdf
            from pypdf import PdfReader
            path = ROOT / "articulo_ztf_vit_rmf.pdf"
            reader = PdfReader(str(path))
            document = pymupdf.open(path)
            if not 4 <= len(reader.pages) <= 6:
                raise AssertionError(f"Extensión fuera de 4-6 páginas: {len(reader.pages)}")
            rendered = ROOT / "tmp/pdfs/ztf_rmf"
            rendered.mkdir(parents=True, exist_ok=True)
            pages = []
            for i, page in enumerate(document):
                target = rendered / f"pagina-{i+1}.png"
                page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False).save(target)
                text = page.get_text()
                if len(text.strip()) < 50 or "\ufffd" in text:
                    raise AssertionError(f"Página vacía o carácter inválido: {i+1}")
                pages.append({"page": i+1, "characters": len(text),
                              "render": str(target.relative_to(ROOT))})
            joined = "\n".join(page.get_text() for page in document)
            for required in ("Sergio Bernardo", "sergio.robles@cimat.mx", "Resumen", "Abstract", "Conclusiones", "99.73", "98.81"):
                if required not in joined:
                    raise AssertionError(f"Contenido ausente del PDF: {required}")
            data["pdf"] = {"path": path.name, "pages": len(reader.pages), "sha256": digest(path),
                           "page_checks": pages, "visual_inspection": "Pendiente de inspección humana del agente sobre los PNG"}
            print("PDF:", len(document), "páginas")
        else:
            after = snapshot()
            changed = [p for p in set(after)|set(data["protected_before"]) if after.get(p)!=data["protected_before"].get(p)]
            data["integrity"]={"unchanged":not changed,"files_checked":len(after),"changes":changed}
            if changed:
                raise AssertionError(f"Archivos protegidos cambiaron: {changed}")
            backup = ROOT / "respaldo_manuscrito_20261116_pre_rmf"
            backup_checks = {
                str(p.relative_to(backup)): digest(p) == digest(PROJECT / p.relative_to(backup))
                for p in backup.rglob("*") if p.is_file()
            }
            if not all(backup_checks.values()):
                raise AssertionError("Los manuscritos originales difieren del respaldo")
            data["integrity"]["original_manuscripts_match_backup"] = backup_checks
    AUDIT.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    print(args.operation, "OK", flush=True)
    if "results" in data:
        print("Comprobaciones de resultados:",len(data["results"]["checks"]))
    if "integrity" in data:
        print(data["integrity"])


if __name__ == "__main__":
    main()
