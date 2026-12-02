import os
import sys
import json
import time
from io import BytesIO
import requests
import numpy as np
from PIL import Image

DETECT_URL = os.getenv("DETECT_URL", "http://localhost:8000/detect")
HEALTH_URL = os.getenv("HEALTH_URL", "http://localhost:8000/health")
N_WARMUP = 10
N_CALLS = 150
LATENCY_THRESHOLD_MS = 150.0

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def seleccionar_imagenes_prueba() -> dict:
    """
    Selecciona imágenes de test para 1, 3 y 6 papas usando sus anotaciones.
    Como el dataset compuesto contiene de 2 a 8 papas, el caso unitario usa
    temporalmente el recorte de una caja ground-truth de una imagen de test.
    """
    casos = {}
    det_test_dir = os.path.join(project_root, 'data', 'detector', 'test')
    gt_path = os.path.join(det_test_dir, 'ground_truth_clases.json')
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"No se encontró {gt_path}.")

    with open(gt_path, 'r', encoding='utf-8') as f:
        gt = json.load(f)

    img_dir = os.path.join(det_test_dir, 'images')
    for img_name in sorted(gt):
        annotations = gt[img_name]
        candidata = os.path.join(img_dir, img_name)
        if annotations and os.path.exists(candidata):
            casos[1] = {"path": candidata, "bbox": annotations[0]["bbox"]}
            break
    if 1 not in casos:
        raise FileNotFoundError("No se encontró caja ground-truth para crear el caso de 1 papa.")

    for objetivo in (3, 6):
        encontrada = None
        for img_name in sorted(gt.keys()):
            if len(gt[img_name]) == objetivo:
                candidata = os.path.join(img_dir, img_name)
                if os.path.exists(candidata):
                    encontrada = {"path": candidata}
                    break
        if not encontrada:
            raise FileNotFoundError(f"No se encontró imagen con exactamente {objetivo} papas en {gt_path}.")
        casos[objetivo] = encontrada

    return casos


def ejecutar_benchmark_caso(session: requests.Session, n_papas: int, caso: dict) -> dict:
    """Ejecuta 10 llamadas de calentamiento y 150 llamadas medidas contra POST /detect."""
    img_path = caso["path"]
    filename = os.path.basename(img_path)
    with Image.open(img_path) as image:
        image = image.convert("RGB")
        if n_papas == 1:
            image = image.crop(tuple(caso["bbox"]))
            filename = f"{os.path.splitext(filename)[0]}_1_papa.jpg"
        image_buffer = BytesIO()
        image.save(image_buffer, format="JPEG")
        img_bytes = image_buffer.getvalue()

    # Warm-up (10 llamadas)
    for _ in range(N_WARMUP):
        r = session.post(DETECT_URL, files={"file": (filename, img_bytes, "image/jpeg")}, timeout=15)
        if r.status_code != 200:
            raise RuntimeError(f"Error en warm-up ({n_papas} papas): {r.status_code} {r.text}")

    # Medición (150 llamadas)
    latencias_ms = []
    ultima_resp = None
    for _ in range(N_CALLS):
        t0 = time.perf_counter()
        r = session.post(DETECT_URL, files={"file": (filename, img_bytes, "image/jpeg")}, timeout=15)
        t1 = time.perf_counter()
        if r.status_code != 200:
            raise RuntimeError(f"Error en medición ({n_papas} papas): {r.status_code} {r.text}")
        latencias_ms.append((t1 - t0) * 1000.0)
        ultima_resp = r.json()

    if len(latencias_ms) != N_CALLS:
        raise RuntimeError(f"Se esperaban {N_CALLS} mediciones para {n_papas} papas; se obtuvieron {len(latencias_ms)}.")

    arr = np.array(latencias_ms, dtype=np.float64)
    return {
        "papas_escena": n_papas,
        "imagen": os.path.relpath(img_path, project_root),
        "bbox_recorte": caso.get("bbox"),
        "exitosas": len(latencias_ms),
        "total": N_CALLS,
        "min_ms": round(float(np.min(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "detecciones_api": len(ultima_resp) if isinstance(ultima_resp, list) else 0,
        "cumple_sla_150ms": bool(np.percentile(arr, 95) < LATENCY_THRESHOLD_MS),
    }


def main():
    print("=" * 72)
    print("BENCHMARK DE LATENCIA POST /detect — HOTPOTATO (1, 3 y 6 PAPAS)")
    print("=" * 72)

    casos = seleccionar_imagenes_prueba()

    session = requests.Session()
    try:
        health = session.get(HEALTH_URL, timeout=5)
        health.raise_for_status()
        health_json = health.json()
        print(f"[OK] API saludable: {health_json}")
    except Exception as e:
        print(f"[ERROR] No se pudo conectar a {HEALTH_URL}: {e}")
        sys.exit(1)

    resultados = []
    for n_papas in (1, 3, 6):
        caso = casos[n_papas]
        print(f"\n-> Evaluando {n_papas} papa(s) [{os.path.basename(caso['path'])}] ({N_WARMUP} warm-up + {N_CALLS} calls)...")
        res = ejecutar_benchmark_caso(session, n_papas, caso)
        resultados.append(res)
        print(
            f"   Exitosas: {res['exitosas']}/{res['total']} | "
            f"Min: {res['min_ms']:.2f} ms | Mean: {res['mean_ms']:.2f} ms | "
            f"P50: {res['p50_ms']:.2f} ms | P95: {res['p95_ms']:.2f} ms | P99: {res['p99_ms']:.2f} ms | "
            f"Detecciones API: {res['detecciones_api']}"
        )

    logs_dir = os.path.join(project_root, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    out_path = os.path.join(logs_dir, 'benchmark_detect.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({"health": health_json, "resultados": resultados}, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"[OK] Resultados guardados en: {out_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
