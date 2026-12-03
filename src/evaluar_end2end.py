"""
Evaluación de punta a punta del sistema de dos etapas (YOLO11n + ResNet18).

La F1 de 0.94 de la sección 6 mide la ResNet18 sobre papas ya recortadas. Este script
mide el sistema completo sobre las composiciones multi-papa del split de prueba:

  1. YOLO11n detecta las papas de cada imagen (conf=0.5, igual que POST /detect).
  2. Cada caja se recorta con 10 % de margen en RGB y la ResNet18 clasifica el lote.
  3. Cada caja real se empareja con la caja detectada de mayor IoU (>= 0.5).
  4. Una papa real que no se detecta cuenta como error ("No detectada").

Usa la clase original guardada por src/datos/componer_multipapa.py en
data/detector/<split>/ground_truth_clases.json.

Uso (desde la raíz del repo):
    python src/evaluar_end2end.py
    python src/evaluar_end2end.py --split test --detector models/detector_papa.pt

Salidas:
    logs/end2end_metricas.json
    figuras/matriz_confusion_end2end.png
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

CLASES = ["Blackspot Bruising", "Dry Rot", "Healthy Potatoes", "Soft Rot"]
SANA = "Healthy Potatoes"
NO_DETECTADA = "No detectada"


def parse_args():
    p = argparse.ArgumentParser(description="Evaluación de punta a punta YOLO11n + ResNet18.")
    p.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "detector"))
    p.add_argument("--split", default="test")
    p.add_argument("--detector", default=str(PROJECT_ROOT / "models" / "detector_papa.pt"))
    p.add_argument("--clasificador", default=str(PROJECT_ROOT / "models" / "defectos_v1.pt"))
    p.add_argument("--conf", type=float, default=0.5, help="Confianza mínima del detector (igual que /detect)")
    p.add_argument("--iou", type=float, default=0.5, help="IoU mínimo para emparejar caja real y detectada")
    p.add_argument("--umbral", type=float, default=0.75, help="Umbral de revisión humana (sección 9.2.c)")
    p.add_argument("--pad", type=float, default=0.10, help="Margen del recorte (igual que /detect)")
    return p.parse_args()


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def emparejar(reales, detectadas, umbral_iou):
    """Emparejamiento voraz por IoU descendente. Devuelve {idx_real: idx_detectada}."""
    pares = []
    for i, r in enumerate(reales):
        for j, d in enumerate(detectadas):
            v = iou(r, d)
            if v >= umbral_iou:
                pares.append((v, i, j))
    pares.sort(reverse=True)
    usadas_r, usadas_d, asignacion = set(), set(), {}
    for _, i, j in pares:
        if i not in usadas_r and j not in usadas_d:
            asignacion[i] = j
            usadas_r.add(i)
            usadas_d.add(j)
    return asignacion


def accion(clase: str, conf: float, umbral: float) -> str:
    if conf < umbral:
        return "revisar"
    return "pasa" if clase == SANA else "separar"


def main():
    args = parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from ultralytics import YOLO
    from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

    from src.modelos.arquitectura import DefectosPapaResNet

    split_dir = Path(args.data_dir) / args.split
    gt_path = split_dir / "ground_truth_clases.json"
    if not gt_path.exists():
        raise SystemExit(f"No existe {gt_path}. Corre primero src/datos/componer_multipapa.py")
    if not Path(args.detector).exists():
        raise SystemExit(f"No existe {args.detector}. Entrena primero con src/entrenar_detector.py")
    ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(args.detector)
    clf = DefectosPapaResNet(num_classes=len(CLASES))
    clf.load_state_dict(torch.load(args.clasificador, map_location=device, weights_only=True))
    clf = clf.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    y_true, y_pred, acciones_reales, acciones_pred = [], [], [], []
    total_reales = total_detectadas = falsos_positivos = 0
    n_revisar = 0

    for nombre_img, anotaciones in ground_truth.items():
        img_path = split_dir / "images" / nombre_img
        if not img_path.exists():
            print(f"[WARN] Falta {img_path}; se omite.")
            continue
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        res = detector.predict(source=image, conf=args.conf, verbose=False)[0]
        cajas_det = res.boxes.xyxy.cpu().numpy().tolist() if res.boxes is not None else []

        # Clasificación en lote de todas las cajas detectadas (mismo recorte que /detect)
        clases_det, confs_det = [], []
        if cajas_det:
            tensores = []
            for x1, y1, x2, y2 in cajas_det:
                px, py = (x2 - x1) * args.pad, (y2 - y1) * args.pad
                crop = image.crop((max(0, int(round(x1 - px))), max(0, int(round(y1 - py))),
                                   min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))))
                tensores.append(tf(crop))
            with torch.no_grad():
                probs = F.softmax(clf(torch.stack(tensores).to(device)), dim=1).cpu().numpy()
            for p in probs:
                k = int(np.argmax(p))
                clases_det.append(CLASES[k])
                confs_det.append(float(p[k]))

        cajas_reales = [a["bbox"] for a in anotaciones]
        clases_reales = [a["clase"] for a in anotaciones]
        asignacion = emparejar(cajas_reales, cajas_det, args.iou)

        total_reales += len(cajas_reales)
        total_detectadas += len(asignacion)
        falsos_positivos += len(cajas_det) - len(asignacion)

        for i, clase_real in enumerate(clases_reales):
            y_true.append(clase_real)
            acciones_reales.append("pasa" if clase_real == SANA else "separar")
            if i in asignacion:
                j = asignacion[i]
                y_pred.append(clases_det[j])
                a = accion(clases_det[j], confs_det[j], args.umbral)
                n_revisar += a == "revisar"
                acciones_pred.append(a)
            else:
                y_pred.append(NO_DETECTADA)
                acciones_pred.append(NO_DETECTADA)

    if not y_true:
        raise SystemExit("No se evaluó ninguna papa; revisa las rutas.")

    # ---- Métricas ---------------------------------------------------------------
    # Con labels=CLASES, una papa no detectada cuenta como fallo de su clase real.
    f1_macro = f1_score(y_true, y_pred, labels=CLASES, average="macro", zero_division=0)
    prec, rec, f1s, sop = precision_recall_fscore_support(y_true, y_pred, labels=CLASES, zero_division=0)
    exactitud = float(np.mean([t == p for t, p in zip(y_true, y_pred)]))

    detectadas_idx = [i for i, p in enumerate(y_pred) if p != NO_DETECTADA]
    f1_solo_detectadas = f1_score([y_true[i] for i in detectadas_idx], [y_pred[i] for i in detectadas_idx],
                                  labels=CLASES, average="macro", zero_division=0) if detectadas_idx else 0.0

    # Métrica operativa: papas enfermas que terminan pasando a pelado y corte
    enfermas = [i for i, a in enumerate(acciones_reales) if a == "separar"]
    escapes = sum(1 for i in enfermas if acciones_pred[i] in ("pasa", NO_DETECTADA))
    sanas = [i for i, a in enumerate(acciones_reales) if a == "pasa"]
    descartes_innecesarios = sum(1 for i in sanas if acciones_pred[i] == "separar")

    etiquetas_cm = CLASES + [NO_DETECTADA]
    cm = confusion_matrix(y_true, y_pred, labels=etiquetas_cm)

    salida = {
        "split": args.split,
        "detector": args.detector,
        "clasificador": args.clasificador,
        "parametros": {"conf": args.conf, "iou": args.iou, "umbral_revision": args.umbral, "pad": args.pad},
        "papas_reales": total_reales,
        "papas_detectadas": total_detectadas,
        "recall_deteccion": round(total_detectadas / total_reales, 4),
        "falsos_positivos_detector": falsos_positivos,
        "f1_macro_end2end": round(float(f1_macro), 4),
        "exactitud_end2end": round(exactitud, 4),
        "f1_macro_solo_detectadas": round(float(f1_solo_detectadas), 4),
        "por_clase": {c: {"precision": round(float(p), 4), "recall": round(float(r), 4),
                          "f1": round(float(f), 4), "soporte": int(s)}
                      for c, p, r, f, s in zip(CLASES, prec, rec, f1s, sop)},
        "porcentaje_a_revision_humana": round(n_revisar / total_reales, 4),
        "enfermas_que_pasan_a_produccion": {"cantidad": escapes, "de": len(enfermas),
                                            "tasa": round(escapes / max(1, len(enfermas)), 4)},
        "sanas_descartadas": {"cantidad": descartes_innecesarios, "de": len(sanas),
                              "tasa": round(descartes_innecesarios / max(1, len(sanas)), 4)},
        "matriz_confusion": {"filas_real": CLASES, "columnas_pred": etiquetas_cm, "valores": cm[:len(CLASES)].tolist()},
    }
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    (logs_dir / "end2end_metricas.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")

    # ---- Figura -----------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm_rows = cm[:len(CLASES)].astype(float)
        cm_norm = cm_rows / np.maximum(cm_rows.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(etiquetas_cm)), etiquetas_cm, rotation=30, ha="right")
        ax.set_yticks(range(len(CLASES)), CLASES)
        for r in range(cm_norm.shape[0]):
            for c in range(cm_norm.shape[1]):
                ax.text(c, r, f"{cm_norm[r, c]:.2f}\n({int(cm_rows[r, c])})", ha="center", va="center",
                        fontsize=8, color="white" if cm_norm[r, c] > 0.5 else "black")
        ax.set_xlabel("Predicción del sistema (YOLO11n + ResNet18)")
        ax.set_ylabel("Clase real")
        ax.set_title(f"Matriz de confusión de punta a punta ({args.split}) · F1 macro = {f1_macro:.3f}")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig_dir = PROJECT_ROOT / "figuras"
        fig_dir.mkdir(exist_ok=True)
        fig.savefig(fig_dir / "matriz_confusion_end2end.png", dpi=200)
    except Exception as e:  # la figura no debe romper la evaluación
        print(f"[WARN] No se pudo generar la figura: {e}")

    print("\n============ EVALUACIÓN DE PUNTA A PUNTA ============")
    print(f"Papas reales: {total_reales} | detectadas: {total_detectadas} "
          f"(recall de detección {salida['recall_deteccion']:.4f}) | falsos positivos: {falsos_positivos}")
    print(f"F1 macro de punta a punta: {f1_macro:.4f} | exactitud: {exactitud:.4f}")
    print(f"F1 macro solo sobre papas detectadas: {f1_solo_detectadas:.4f}")
    print(f"A revisión humana (conf < {args.umbral}): {salida['porcentaje_a_revision_humana']:.2%}")
    print(f"Enfermas que pasarían a producción: {escapes}/{len(enfermas)} | "
          f"sanas descartadas: {descartes_innecesarios}/{len(sanas)}")
    print("Guardado: logs/end2end_metricas.json y figuras/matriz_confusion_end2end.png")


if __name__ == "__main__":
    main()
