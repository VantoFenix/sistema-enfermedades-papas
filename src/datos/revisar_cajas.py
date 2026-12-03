"""
Prepara la revisión visual de las cajas Otsu (sección 4.1 del informe).

Toma N imágenes al azar de data/detector_otsu (todas las particiones), dibuja su caja
en verde y arma láminas de 4 x 5 imágenes numeradas para revisarlas rápido a ojo.
También genera una planilla CSV para anotar el resultado de cada caja.

Uso (desde la raíz del repo):
    python src/datos/revisar_cajas.py              # 100 cajas, semilla 42
    python src/datos/revisar_cajas.py --n 60

Salidas:
    revision_cajas/lamina_01.jpg ... lamina_05.jpg
    revision_cajas/planilla_revision.csv   (columna "resultado" para llenar)
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def leer_cajas(label_path: Path, w: int, h: int):
    cajas = []
    if not label_path.exists():
        return cajas
    for linea in label_path.read_text(encoding="utf-8").splitlines():
        partes = linea.split()
        if len(partes) != 5:
            continue
        _, cx, cy, bw, bh = map(float, partes)
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cajas.append((x1, y1, x2, y2))
    return cajas


def main():
    p = argparse.ArgumentParser(description="Láminas para revisar a ojo las cajas Otsu.")
    p.add_argument("--origen", default=str(PROJECT_ROOT / "data" / "detector_otsu"))
    p.add_argument("--destino", default=str(PROJECT_ROOT / "revision_cajas"))
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    origen = Path(args.origen)
    imagenes = sorted(origen.glob("*/images/*.*"))
    if not imagenes:
        raise SystemExit(f"No hay imágenes en {origen}. Corre primero src/datos/cajas_otsu.py")
    random.seed(args.seed)
    muestra = random.sample(imagenes, min(args.n, len(imagenes)))

    destino = Path(args.destino)
    destino.mkdir(exist_ok=True)
    lado, cols, filas = 256, 5, 4
    por_lamina = cols * filas
    filas_csv = []

    for inicio in range(0, len(muestra), por_lamina):
        lamina = np.full((filas * lado, cols * lado, 3), 255, np.uint8)
        for k, img_path in enumerate(muestra[inicio:inicio + por_lamina]):
            num = inicio + k + 1
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            label = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
            for x1, y1, x2, y2 in leer_cajas(label, w, h):
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), max(2, w // 150))
            esc = lado / max(h, w)
            peq = cv2.resize(img, (int(w * esc), int(h * esc)), interpolation=cv2.INTER_AREA)
            celda = np.full((lado, lado, 3), 255, np.uint8)
            oy, ox = (lado - peq.shape[0]) // 2, (lado - peq.shape[1]) // 2
            celda[oy:oy + peq.shape[0], ox:ox + peq.shape[1]] = peq
            cv2.rectangle(celda, (0, 0), (44, 26), (0, 0, 0), -1)
            cv2.putText(celda, str(num), (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            r, c = divmod(k, cols)
            lamina[r * lado:(r + 1) * lado, c * lado:(c + 1) * lado] = celda
            filas_csv.append({"numero": num, "lamina": inicio // por_lamina + 1,
                              "split": img_path.parent.parent.name, "imagen": img_path.name,
                              "resultado": "", "comentario": ""})
        cv2.imwrite(str(destino / f"lamina_{inicio // por_lamina + 1:02d}.jpg"), lamina)

    with open(destino / "planilla_revision.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(filas_csv[0].keys()))
        wr.writeheader()
        wr.writerows(filas_csv)

    print(f"Listo: {len(muestra)} cajas en {destino}")
    print("Abre cada lámina y llena la columna 'resultado' de planilla_revision.csv con:")
    print("  correcta | floja (mucho fondo) | cortada (deja fuera parte de la papa) | incorrecta")


if __name__ == "__main__":
    main()