"""
Genera un video que simula la banda transportadora para la demo en vivo.

Toma imágenes de tubérculos (las del conjunto de prueba o fotos propias), las coloca
sobre una banda de fondo blanco y la desplaza de izquierda a derecha, de modo que cada
papa cruza la línea virtual del expulsor. El video se reproduce con:

    python src/inferencia_camara.py --source video_cinta.mp4

Uso (desde la raíz del repo):
    # Composiciones multi-papa del conjunto de prueba (por defecto)
    python src/crear_video_cinta.py

    # Fotos de una sola papa por clase (PotatoCare, split test)
    python src/crear_video_cinta.py --origen data/Potato_Particionado/test --n 16

    # Fotos propias copiadas desde el celular
    python src/crear_video_cinta.py --origen fotos_celular --n 12
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    p = argparse.ArgumentParser(description="Video de banda transportadora para la demo.")
    p.add_argument("--origen", default=str(PROJECT_ROOT / "data" / "detector" / "test" / "images"),
                   help="Carpeta con imágenes (se buscan también en subcarpetas)")
    p.add_argument("--salida", default=str(PROJECT_ROOT / "video_cinta.mp4"))
    p.add_argument("--n", type=int, default=10, help="Cantidad de imágenes a usar")
    p.add_argument("--alto", type=int, default=720, help="Alto del video en px")
    p.add_argument("--ancho", type=int, default=1280, help="Ancho del video en px")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--velocidad", type=int, default=6, help="Píxeles que avanza la banda por frame")
    p.add_argument("--escala", type=float, default=0.4,
                   help="Alto de cada imagen como fracción del alto del video (0.4 = tubérculos de tamaño similar al entrenamiento)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    origen = Path(args.origen)
    imagenes = sorted(f for f in origen.rglob("*") if f.suffix.lower() in EXTS)
    if not imagenes:
        raise SystemExit(f"No se encontraron imágenes en {origen}")
    random.seed(args.seed)
    muestra = random.sample(imagenes, min(args.n, len(imagenes)))

    # Cada imagen se escala a una fracción del alto (por defecto 40 %) y se separa con espacio blanco.
    # Un tamaño moderado mantiene a los tubérculos en el rango de tamaños con que se entrenó el detector.
    alto_img = int(args.alto * args.escala)
    separacion = int(args.ancho * 0.25)
    piezas = []
    for f in muestra:
        img = cv2.imread(str(f))
        if img is None:
            print(f"[WARN] No se pudo leer {f}; se omite.")
            continue
        esc = alto_img / img.shape[0]
        img = cv2.resize(img, (max(1, int(img.shape[1] * esc)), alto_img), interpolation=cv2.INTER_AREA)
        piezas.append(img)
    if not piezas:
        raise SystemExit("Ninguna imagen se pudo leer.")

    # Banda larga: margen blanco inicial (pantalla vacía), imágenes separadas y margen final
    margen_y = (args.alto - alto_img) // 2
    largo = args.ancho + sum(pz.shape[1] + separacion for pz in piezas) + args.ancho
    banda = np.full((args.alto, largo, 3), 255, np.uint8)
    x = args.ancho
    for pz in piezas:
        banda[margen_y:margen_y + alto_img, x:x + pz.shape[1]] = pz
        x += pz.shape[1] + separacion

    # La banda avanza hacia la derecha: la ventana visible recorre la banda de derecha a izquierda
    escritor = cv2.VideoWriter(args.salida, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.ancho, args.alto))
    if not escritor.isOpened():
        raise SystemExit("No se pudo crear el video (códec mp4v).")
    frames = 0
    for inicio in range(largo - args.ancho, -1, -args.velocidad):
        escritor.write(np.ascontiguousarray(banda[:, inicio:inicio + args.ancho]))
        frames += 1
    escritor.release()

    print(f"Video generado: {args.salida}")
    print(f"Imágenes usadas: {len(piezas)} | Frames: {frames} | Duración: {frames / args.fps:.1f} s")
    print("Reprodúcelo en la demo con:")
    print(f"  python src/inferencia_camara.py --source {Path(args.salida).name}")


if __name__ == "__main__":
    main()