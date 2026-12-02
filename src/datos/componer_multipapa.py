import os
import sys
import json
import shutil
import random
import argparse
import cv2
import numpy as np
from tqdm import tqdm

# Asegurar que la raíz del proyecto esté en el path para reutilizar módulos propios
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.datos.cajas_otsu import obtener_mascara_y_bbox_otsu

CANVAS_SIZE = 640
MAX_IOU = 0.30
SPLITS_CONFIG = {
    "train": 1500,
    "val": 300,
    "test": 300,
}

MAPEO_CLASES = {
    "Blackspot Bruising Care": "Blackspot Bruising",
    "Dry Rot Care": "Dry Rot",
    "Healthy Potatoes": "Healthy Potatoes",
    "Soft Rot Care": "Soft Rot",
}


def set_seed(seed: int = 42) -> None:
    """Fija las semillas para garantizar composiciones deterministas."""
    random.seed(seed)
    np.random.seed(seed)


def calcular_iou(box_a, box_b) -> float:
    """Calcula Intersection over Union (IoU) entre dos cajas [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / float(union) if union > 0 else 0.0


def cargar_recortes_split(split_dir: str, max_lado: int = 280) -> list:
    """
    Extrae recortes limpios (BGR + máscara Otsu) exclusivamente del split indicado.
    Aplica el mismo filtro de calidad Otsu [5%, 98%] para no usar máscaras corruptas.
    """
    extensiones = (".jpg", ".jpeg", ".png", ".bmp")
    recortes = []

    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"No se encontró el split: {split_dir}")

    for clase_dir in sorted(os.listdir(split_dir)):
        ruta_clase = os.path.join(split_dir, clase_dir)
        if not os.path.isdir(ruta_clase):
            continue

        clase_nombre = MAPEO_CLASES.get(clase_dir, clase_dir)
        archivos = sorted(f for f in os.listdir(ruta_clase) if f.lower().endswith(extensiones))

        for archivo in archivos:
            img_bgr = cv2.imread(os.path.join(ruta_clase, archivo))
            if img_bgr is None:
                continue

            bbox, mascara, rect_xywh, _, _ = obtener_mascara_y_bbox_otsu(
                img_bgr, min_area=0.05, max_area=0.98
            )
            if bbox is None:
                continue

            x, y, w, h = rect_xywh
            crop_bgr = img_bgr[y : y + h, x : x + w].copy()
            crop_mask = mascara[y : y + h, x : x + w].copy()

            # Limitar tamaño base para optimizar memoria y velocidad de rotación
            lado_mayor = max(w, h)
            if lado_mayor > max_lado:
                escala = max_lado / float(lado_mayor)
                nw = max(1, int(round(w * escala)))
                nh = max(1, int(round(h * escala)))
                crop_bgr = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                crop_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

            recortes.append({
                "bgr": crop_bgr,
                "mask": crop_mask,
                "clase": clase_nombre,
            })

    if not recortes:
        raise RuntimeError(f"No se obtuvieron recortes válidos desde {split_dir}")
    return recortes


def generar_fondo(size: int, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """
    Genera fondos sintéticos texturizados con iluminación variable simulando:
    banda transportadora oscura, acero/gris industrial, mesa industrial o tela/lona.
    """
    tipo = rng.choice(["banda_oscura", "banda_gris", "mesa_industrial", "tela_lona", "superficie_clara"])

    if tipo == "banda_oscura":
        base_val = rng.randint(28, 58)
        fondo = np.full((size, size, 3), (base_val, base_val + 2, base_val + 4), dtype=np.float32)
        # Ranuras horizontales de banda transportadora
        paso = rng.randint(14, 24)
        for y in range(0, size, paso):
            fondo[y : y + 3, :, :] -= rng.uniform(6.0, 12.0)
        ruido_sigma = 6.5

    elif tipo == "banda_gris":
        base_val = rng.randint(95, 145)
        fondo = np.full((size, size, 3), (base_val, base_val, base_val), dtype=np.float32)
        # Vetas direccionales de metal/goma cepillada
        streaks = np_rng.normal(0, 5.0, (1, size, 1)).astype(np.float32)
        fondo += streaks
        ruido_sigma = 5.5

    elif tipo == "mesa_industrial":
        b = rng.randint(70, 115)
        g = b + rng.randint(15, 35)
        r = g + rng.randint(15, 35)
        fondo = np.full((size, size, 3), (b, g, r), dtype=np.float32)
        # Textura sutil de veta lineal
        streaks = np_rng.normal(0, 6.0, (size, 1, 1)).astype(np.float32)
        fondo += streaks
        ruido_sigma = 5.0

    elif tipo == "tela_lona":
        b = rng.randint(155, 195)
        g = b + rng.randint(8, 20)
        r = g + rng.randint(6, 18)
        fondo = np.full((size, size, 3), (b, g, r), dtype=np.float32)
        # Trama cruzada sutil de tejido
        grid_x = (np.arange(size) % 6 < 2).astype(np.float32)[None, :, None]
        grid_y = (np.arange(size) % 6 < 2).astype(np.float32)[:, None, None]
        fondo -= (grid_x + grid_y) * rng.uniform(3.5, 7.0)
        ruido_sigma = 4.5

    else:  # superficie_clara
        base_val = rng.randint(200, 238)
        fondo = np.full((size, size, 3), (base_val, base_val - 2, base_val - 4), dtype=np.float32)
        ruido_sigma = 4.0

    # Gradiente suave direccional para simular variación de iluminación
    gx = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    gy = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xv, yv = np.meshgrid(gx, gy)
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * xv + np.sin(ang) * yv) * rng.uniform(10.0, 24.0)
    fondo += grad[:, :, None]

    # Ruido gaussiano de sensor
    ruido = np_rng.normal(0, ruido_sigma, (size, size, 3)).astype(np.float32)
    fondo = np.clip(fondo + ruido, 0, 255).astype(np.uint8)
    return fondo


def transformar_recorte(recorte: dict, rng: random.Random):
    """
    Aplica cambio de escala, rotación aleatoria (0-360°), ajuste ligero de brillo/contraste
    y retorna el recorte ajustado y su máscara re-acotada.
    """
    bgr = recorte["bgr"]
    mask = recorte["mask"]
    h, w = bgr.shape[:2]

    # 1. Cambio de escala (lado mayor objetivo entre 100 y 215 px en lienzo 640x640)
    target_size = rng.randint(100, 215)
    scale = target_size / float(max(h, w))
    nw = max(24, int(round(w * scale)))
    nh = max(24, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    bgr_scaled = cv2.resize(bgr, (nw, nh), interpolation=interp)
    mask_scaled = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    # 2. Rotación aleatoria con expansión de lienzo para evitar recortes
    angle = rng.uniform(0.0, 360.0)
    center = (nw / 2.0, nh / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_val = abs(rot_mat[0, 0])
    sin_val = abs(rot_mat[0, 1])
    bound_w = int(nh * sin_val + nw * cos_val) + 2
    bound_h = int(nh * cos_val + nw * sin_val) + 2
    rot_mat[0, 2] += (bound_w / 2.0) - center[0]
    rot_mat[1, 2] += (bound_h / 2.0) - center[1]

    bgr_rot = cv2.warpAffine(
        bgr_scaled, rot_mat, (bound_w, bound_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    mask_rot = cv2.warpAffine(
        mask_scaled, rot_mat, (bound_w, bound_h), flags=cv2.INTER_NEAREST, borderValue=0
    )

    # Re-acotar estrictamente a la máscara rotada
    coords = cv2.findNonZero(mask_rot)
    if coords is None:
        return None, None
    rx, ry, rw, rh = cv2.boundingRect(coords)
    if rw < 16 or rh < 16:
        return None, None

    bgr_final = bgr_rot[ry : ry + rh, rx : rx + rw]
    mask_final = mask_rot[ry : ry + rh, rx : rx + rw]

    # 3. Variación sutil de iluminación sobre el tubérculo
    alpha = rng.uniform(0.90, 1.10)
    beta = rng.uniform(-10.0, 10.0)
    bgr_final = np.clip(bgr_final.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return bgr_final, mask_final


def pegar_con_sombra(canvas: np.ndarray, obj_bgr: np.ndarray, obj_mask: np.ndarray, x1: int, y1: int, rng: random.Random) -> None:
    """
    Pega el tubérculo en (x1, y1) con sombra suave proyectada y difuminado ligero de bordes.
    """
    ch, cw = canvas.shape[:2]
    oh, ow = obj_bgr.shape[:2]

    # 1. Sombra suave proyectada
    dx = rng.randint(4, 10)
    dy = rng.randint(4, 10)
    shadow_alpha = cv2.GaussianBlur(obj_mask, (15, 15), 0).astype(np.float32) / 255.0
    shadow_strength = rng.uniform(0.28, 0.42)

    sx1 = max(0, x1 + dx)
    sy1 = max(0, y1 + dy)
    sx2 = min(cw, x1 + dx + ow)
    sy2 = min(ch, y1 + dy + oh)

    if sx2 > sx1 and sy2 > sy1:
        ox1 = sx1 - (x1 + dx)
        oy1 = sy1 - (y1 + dy)
        ox2 = ox1 + (sx2 - sx1)
        oy2 = oy1 + (sy2 - sy1)

        s_mask = shadow_alpha[oy1:oy2, ox1:ox2, None] * shadow_strength
        region = canvas[sy1:sy2, sx1:sx2].astype(np.float32)
        canvas[sy1:sy2, sx1:sx2] = np.clip(region * (1.0 - s_mask), 0, 255).astype(np.uint8)

    # 2. Pegado suave del objeto (suavizado 3x3 en máscara binaria para evitar diente de sierra)
    alpha = cv2.GaussianBlur(obj_mask, (3, 3), 0).astype(np.float32) / 255.0
    alpha_3c = alpha[:, :, None]

    roi = canvas[y1 : y1 + oh, x1 : x1 + ow].astype(np.float32)
    blended = obj_bgr.astype(np.float32) * alpha_3c + roi * (1.0 - alpha_3c)
    canvas[y1 : y1 + oh, x1 : x1 + ow] = np.clip(blended, 0, 255).astype(np.uint8)


def componer_imagen(recortes: list, rng: random.Random, np_rng: np.random.Generator):
    """
    Compone una imagen sintética 640x640 con 2 a 8 papas respetando IoU máximo <= 0.30.
    Retorna (imagen_bgr, lista_anotaciones).
    """
    for _intento_global in range(5):
        canvas = generar_fondo(CANVAS_SIZE, rng, np_rng)
        n_objetivo = rng.randint(2, 8)
        cajas_colocadas = []
        anotaciones = []

        for _ in range(n_objetivo):
            recorte = rng.choice(recortes)
            obj_bgr, obj_mask = transformar_recorte(recorte, rng)
            if obj_bgr is None:
                continue

            oh, ow = obj_bgr.shape[:2]
            if ow >= CANVAS_SIZE - 16 or oh >= CANVAS_SIZE - 16:
                continue

            margen = 8
            max_x = CANVAS_SIZE - ow - margen
            max_y = CANVAS_SIZE - oh - margen
            if max_x <= margen or max_y <= margen:
                continue

            for _pos_try in range(45):
                x1 = rng.randint(margen, max_x)
                y1 = rng.randint(margen, max_y)
                x2 = x1 + ow
                y2 = y1 + oh
                nueva_caja = [x1, y1, x2, y2]

                if all(calcular_iou(nueva_caja, prev) <= MAX_IOU for prev in cajas_colocadas):
                    pegar_con_sombra(canvas, obj_bgr, obj_mask, x1, y1, rng)
                    cajas_colocadas.append(nueva_caja)
                    anotaciones.append({
                        "bbox": nueva_caja,
                        "clase": recorte["clase"],
                    })
                    break

        if len(anotaciones) >= 2:
            return canvas, anotaciones

    raise RuntimeError("No se pudo generar una composición válida con al menos 2 papas.")


def generar_dataset_multipapa(origen: str, destino: str, seed: int = 42) -> dict:
    """Genera las composiciones por split sin fuga de datos y crea data.yaml."""
    set_seed(seed)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    if os.path.exists(destino):
        shutil.rmtree(destino)
    os.makedirs(destino, exist_ok=True)

    estadisticas = {}

    for split, cantidad in SPLITS_CONFIG.items():
        split_origen = os.path.join(origen, split)
        print(f"\nCargando recortes Otsu desde '{split_origen}'...")
        recortes = cargar_recortes_split(split_origen)
        print(f"  -> {len(recortes)} tubérculos válidos disponibles para '{split}'.")

        dir_images = os.path.join(destino, split, "images")
        dir_labels = os.path.join(destino, split, "labels")
        os.makedirs(dir_images, exist_ok=True)
        os.makedirs(dir_labels, exist_ok=True)

        ground_truth = {}
        total_cajas = 0
        conteo_clases = {}

        for idx in tqdm(range(cantidad), desc=f"Componiendo {split} ({cantidad} imgs)"):
            img_comp, anotaciones = componer_imagen(recortes, rng, np_rng)
            img_name = f"{split}_{idx:04d}.jpg"
            lbl_name = f"{split}_{idx:04d}.txt"

            cv2.imwrite(
                os.path.join(dir_images, img_name),
                img_comp,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )

            lineas_yolo = []
            for ann in anotaciones:
                x1, y1, x2, y2 = ann["bbox"]
                cx = (x1 + x2) / (2.0 * CANVAS_SIZE)
                cy = (y1 + y2) / (2.0 * CANVAS_SIZE)
                nw = (x2 - x1) / float(CANVAS_SIZE)
                nh = (y2 - y1) / float(CANVAS_SIZE)
                lineas_yolo.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

                clase = ann["clase"]
                conteo_clases[clase] = conteo_clases.get(clase, 0) + 1
                total_cajas += 1

            with open(os.path.join(dir_labels, lbl_name), "w", encoding="utf-8") as f:
                f.write("\n".join(lineas_yolo) + "\n")

            ground_truth[img_name] = anotaciones

        gt_path = os.path.join(destino, split, "ground_truth_clases.json")
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump(ground_truth, f, indent=2, ensure_ascii=False)

        estadisticas[split] = {
            "imagenes": cantidad,
            "total_cajas": total_cajas,
            "promedio_papas_por_img": round(total_cajas / float(cantidad), 2),
            "clases": conteo_clases,
        }

    # Crear data/detector/data.yaml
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

    return estadisticas


def main():
    default_origen = os.path.join(project_root, "data", "Potato_Particionado")
    default_destino = os.path.join(project_root, "data", "detector")

    parser = argparse.ArgumentParser(
        description="Genera composiciones multi-papa 640x640 para YOLO11n sin data leakage."
    )
    parser.add_argument("--origen", default=default_origen, help="Ruta a Potato_Particionado")
    parser.add_argument("--destino", default=default_destino, help="Ruta de salida para detector")
    parser.add_argument("--seed", type=int, default=42, help="Semilla de reproducibilidad")
    args = parser.parse_args()

    print("=" * 72)
    print("GENERACIÓN DE DATASET MULTI-PAPA (640x640, IoU <= 30%)")
    print("=" * 72)
    print(f"Origen : {args.origen}")
    print(f"Destino: {args.destino}")
    print(f"Seed   : {args.seed}")

    stats = generar_dataset_multipapa(args.origen, args.destino, seed=args.seed)

    print("\n" + "=" * 72)
    print("RESUMEN DE COMPOSICIONES GENERADAS")
    print("=" * 72)
    for split in ["train", "val", "test"]:
        s = stats[split]
        print(
            f"[{split.upper():5s}] Imágenes: {s['imagenes']:4d} | "
            f"Cajas totales: {s['total_cajas']:5d} | "
            f"Promedio/img: {s['promedio_papas_por_img']:.2f}"
        )
        print(f"        Distribución real de clases: {s['clases']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
