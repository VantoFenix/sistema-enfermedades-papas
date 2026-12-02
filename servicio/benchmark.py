import os
import sys
import json
import time
import glob
import requests
import numpy as np

DETECT_URL = os.getenv("DETECT_URL", "http://localhost:8000/detect")
HEALTH_URL = os.getenv("HEALTH_URL", "http://localhost:8000/health")
N_WARMUP = 10
N_CALLS = 150
LATENCY_THRESHOLD_MS = 150.0

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def seleccionar_imagenes_prueba() -> dict:
    """
    Selecciona imágenes reales del conjunto de test para 1, 3 y 6 papas:
    - 1 papa: data/detector_otsu/test/images/ (o data/Potato_Particionado/test/)
    - 3 y 6 papas: data/detector/test/images/ usando ground_truth_clases.json
    """
    casos = {}

    # Caso 1 papa
    otsu_imgs = sorted(glob.glob(os.path.join(project_root, 'data', 'detector_otsu', 'test', 'images', '*.jpg')))
    if not otsu_imgs:
        otsu_imgs = sorted(glob.glob(os.path.join(project_root, 'data', 'Potato_Particionado', 'test', '**', '*.jpg'), recursive=True))
    if not otsu_imgs:
        raise FileNotFoundError("No se encontró imagen de prueba para el caso de 1 papa.")
    casos[1] = otsu_imgs[0]

    # Casos 3 y 6 papas desde data/detector/test/
    det_test_dir = os.path.join(project_root, 'data', 'detector', 'test')
    gt_path = os.path.join(det_test_dir, 'ground_truth_clases.json')
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"No se encontró {gt_path}.")

    with open(gt_path, 'r', encoding='utf-8') as f:
        gt = json.load(f)

    for objetivo in (3, 6):
        encontrada = None
        for img_name in sorted(gt.keys()):
            if len(gt[img_name]) == objetivo:
                candidata = os.path.join(det_test_dir, 'images', img_name)
                if os.path.exists(candidata):
                    encontrada = candidata
                    break
        if not encontrada:
            raise FileNotFoundError(f"No se encontró imagen con exactamente {objetivo} papas en {gt_path}.")
        casos[objetivo] = encontrada

    return casos


def ejecutar_benchmark_caso(session: requests.Session, n_papas: int, img_path: str) -> dict:
    """Ejecuta 10 llamadas de calentamiento y 150 llamadas medidas contra POST /detect."""
    with open(img_path, 'rb') as f:
        img_bytes = f.read()

    filename = os.path.basename(img_path)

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
        if r.status_code == 200:
            latencias_ms.append((t1 - t0) * 1000.0)
            ultima_resp = r.json()

    if not latencias_ms:
        raise RuntimeError(f"Ninguna llamada exitosa para el caso de {n_papas} papas.")

    arr = np.array(latencias_ms, dtype=np.float64)
    return {
        "papas_escena": n_papas,
        "imagen": os.path.relpath(img_path, project_root),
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
        img_path = casos[n_papas]
        print(f"\n-> Evaluando {n_papas} papa(s) [{os.path.basename(img_path)}] ({N_WARMUP} warm-up + {N_CALLS} calls)...")
        res = ejecutar_benchmark_caso(session, n_papas, img_path)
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
