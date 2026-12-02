import os
import sys
import shutil
import random
import argparse
import cv2
import numpy as np


def set_seed(seed: int = 42) -> None:
    """Fija las semillas para garantizar ejecución determinista."""
    random.seed(seed)
    np.random.seed(seed)


def obtener_mascara_y_bbox_otsu(img_bgr: np.ndarray, min_area: float = 0.05, max_area: float = 0.98):
    """
    Aplica segmentación por umbral de Otsu (siguiendo 02_preprocesamiento_senales.ipynb),
    obtiene el contorno externo más grande y retorna la máscara binaria limpia del tubérculo,
    la caja en píxeles (x, y, w, h) y la bounding box normalizada YOLO (cx, cy, w, h).

    Retorna:
        (bbox_yolo, mascara_objeto, rect_xywh, area_ratio, motivo_descarte)
    """
    img_h, img_w = img_bgr.shape[:2]
    total_area = float(img_w * img_h)
    if total_area <= 0:
        return None, None, None, 0.0, "dimensiones_invalidas"

    # 1. Conversión a escala de grises y umbralización Otsu invertida
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, mascara = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 2. Apertura morfológica para eliminar ruido y reflejos pequeños
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)

    # 3. Corrección de inversión si más del 70% es blanco (papa ocupa encuadre o fondo oscuro)
    if cv2.countNonZero(mascara) > mascara.size * 0.7:
        mascara = cv2.bitwise_not(mascara)

    # 4. Contorno externo más grande
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None, None, None, 0.0, "sin_contornos"

    contorno_principal = max(contornos, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contorno_principal)
    bbox_area_ratio = (w * h) / total_area

    # 5. Filtro de calidad automático para fallos de Otsu (ej. pulpa clara sobre fondo blanco)
    if bbox_area_ratio < min_area:
        return None, None, None, bbox_area_ratio, f"area_menor_min ({bbox_area_ratio:.4f} < {min_area})"
    if bbox_area_ratio > max_area:
        return None, None, None, bbox_area_ratio, f"area_mayor_max ({bbox_area_ratio:.4f} > {max_area})"

    # Máscara limpia rellenando únicamente el contorno principal para evitar artefactos externos
    mascara_objeto = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.drawContours(mascara_objeto, [contorno_principal], -1, 255, thickness=cv2.FILLED)

    # 6. Normalización YOLO: (cx, cy, w, h) en [0, 1]
    cx = min(max((x + w / 2.0) / img_w, 0.0), 1.0)
    cy = min(max((y + h / 2.0) / img_h, 0.0), 1.0)
    nw = min(max(w / float(img_w), 0.0), 1.0)
    nh = min(max(h / float(img_h), 0.0), 1.0)

    return (cx, cy, nw, nh), mascara_objeto, (x, y, w, h), bbox_area_ratio, None


def calcular_bbox_otsu(img_bgr: np.ndarray, min_area: float = 0.05, max_area: float = 0.98):
    """
    Calcula la bounding box normalizada YOLO (cx, cy, w, h) mediante segmentación Otsu.

    Retorna:
        (bbox_yolo, area_ratio, motivo_descarte)
    """
    bbox_yolo, _, _, area_ratio, motivo = obtener_mascara_y_bbox_otsu(
        img_bgr, min_area=min_area, max_area=max_area
    )
    return bbox_yolo, area_ratio, motivo


def procesar_splits(origen: str, destino: str, seed: int = 42, min_area: float = 0.05, max_area: float = 0.98) -> dict:
    """
    Recorre train, val y test de manera aislada (sin mezclar splits) generando
    el dataset YOLO de 1 clase ('papa', id=0) en destino/{split}/{images,labels}.
    """
    set_seed(seed)

    if not os.path.isdir(origen):
        raise FileNotFoundError(f"No se encontró el directorio de origen: {origen}")

    splits = ["train", "val", "test"]
    extensiones_validas = (".jpg", ".jpeg", ".png", ".bmp")
    resumen = {}

    if os.path.exists(destino):
        shutil.rmtree(destino)

    for split in splits:
        split_origen = os.path.join(origen, split)
        if not os.path.isdir(split_origen):
            print(f"[WARN] Split '{split}' no encontrado en {split_origen}. Se omite.")
            continue

        dir_images = os.path.join(destino, split, "images")
        dir_labels = os.path.join(destino, split, "labels")
        os.makedirs(dir_images, exist_ok=True)
        os.makedirs(dir_labels, exist_ok=True)

        total = 0
        aceptadas = 0
        descartadas = 0
        motivos = {"area_menor": 0, "area_mayor": 0, "lectura_o_contorno": 0}
        descartadas_por_clase = {}

        for clase in sorted(os.listdir(split_origen)):
            ruta_clase = os.path.join(split_origen, clase)
            if not os.path.isdir(ruta_clase):
                continue

            clase_slug = clase.replace(" ", "_")
            archivos = sorted(
                f for f in os.listdir(ruta_clase) if f.lower().endswith(extensiones_validas)
            )

            for archivo in archivos:
                total += 1
                ruta_img = os.path.join(ruta_clase, archivo)
                img_bgr = cv2.imread(ruta_img)
                if img_bgr is None:
                    descartadas += 1
                    motivos["lectura_o_contorno"] += 1
                    descartadas_por_clase[clase] = descartadas_por_clase.get(clase, 0) + 1
                    continue

                bbox, _, motivo = calcular_bbox_otsu(img_bgr, min_area=min_area, max_area=max_area)
                if bbox is None:
                    descartadas += 1
                    if motivo and motivo.startswith("area_menor_min"):
                        motivos["area_menor"] += 1
                    elif motivo and motivo.startswith("area_mayor_max"):
                        motivos["area_mayor"] += 1
                    else:
                        motivos["lectura_o_contorno"] += 1
                    descartadas_por_clase[clase] = descartadas_por_clase.get(clase, 0) + 1
                    continue

                stem, ext = os.path.splitext(archivo)
                nombre_base = f"{clase_slug}__{stem}"
                destino_img = os.path.join(dir_images, f"{nombre_base}{ext.lower()}")
                destino_lbl = os.path.join(dir_labels, f"{nombre_base}.txt")

                shutil.copy2(ruta_img, destino_img)
                cx, cy, nw, nh = bbox
                with open(destino_lbl, "w", encoding="utf-8") as f:
                    f.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

                aceptadas += 1

        resumen[split] = {
            "total": total,
            "aceptadas": aceptadas,
            "descartadas": descartadas,
            "motivos": motivos,
            "descartadas_por_clase": descartadas_por_clase,
        }

    # Generar data.yaml para entrenamiento directo con Ultralytics YOLO11n
    yaml_path = os.path.join(destino, "data.yaml")
    ruta_abs = os.path.abspath(destino).replace("\\", "/")
    yaml_content = (
        f"path: {ruta_abs}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n\n"
        f"nc: 1\n"
        f"names: ['papa']\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    return resumen


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    default_origen = os.path.join(project_root, "data", "Potato_Particionado")
    default_destino = os.path.join(project_root, "data", "detector_otsu")

    parser = argparse.ArgumentParser(
        description="Genera dataset YOLO (1 clase 'papa') usando segmentación Otsu sin fuga entre splits."
    )
    parser.add_argument("--origen", default=default_origen, help="Ruta a Potato_Particionado")
    parser.add_argument("--destino", default=default_destino, help="Ruta de salida para detector_otsu")
    parser.add_argument("--seed", type=int, default=42, help="Semilla de reproducibilidad")
    parser.add_argument("--min-area", type=float, default=0.05, help="Proporción mínima aceptada del bbox")
    parser.add_argument("--max-area", type=float, default=0.98, help="Proporción máxima aceptada del bbox")
    args = parser.parse_args()

    print("=" * 72)
    print("GENERACIÓN DE DATASET YOLO ('papa') CON SEGMENTACIÓN OTSU")
    print("=" * 72)
    print(f"Origen : {args.origen}")
    print(f"Destino: {args.destino}")
    print(f"Seed   : {args.seed} | Filtro de área: [{args.min_area:.0%}, {args.max_area:.0%}]")
    print("-" * 72)

    resumen = procesar_splits(
        origen=args.origen,
        destino=args.destino,
        seed=args.seed,
        min_area=args.min_area,
        max_area=args.max_area,
    )

    total_global = 0
    aceptadas_global = 0
    descartadas_global = 0

    for split in ["train", "val", "test"]:
        if split not in resumen:
            continue
        r = resumen[split]
        total_global += r["total"]
        aceptadas_global += r["aceptadas"]
        descartadas_global += r["descartadas"]
        tasa_desc = (r["descartadas"] / r["total"] * 100.0) if r["total"] > 0 else 0.0

        print(
            f"[{split.upper():5s}] Total: {r['total']:4d} | "
            f"Procesadas (OK): {r['aceptadas']:4d} | "
            f"Descartadas: {r['descartadas']:3d} ({tasa_desc:.2f}%) | "
            f"Motivos -> <5%: {r['motivos']['area_menor']}, "
            f">98%: {r['motivos']['area_mayor']}, "
            f"sin contorno/lectura: {r['motivos']['lectura_o_contorno']}"
        )
        if r["descartadas_por_clase"]:
            detalle = ", ".join(f"{k}: {v}" for k, v in sorted(r["descartadas_por_clase"].items()))
            print(f"        Descartadas por clase: {detalle}")

    print("-" * 72)
    tasa_global = (descartadas_global / total_global * 100.0) if total_global > 0 else 0.0
    print(
        f"[TOTAL] Total: {total_global:4d} | "
        f"Procesadas (OK): {aceptadas_global:4d} | "
        f"Descartadas: {descartadas_global:3d} ({tasa_global:.2f}%)"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
