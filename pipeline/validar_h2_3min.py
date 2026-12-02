import os
import sys
import glob
import json
import time
import queue
import base64
import socket
import argparse
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from pipeline.streaming_job import get_models, inferir_lote_base64


def cargar_frames_base64(max_imagenes: int = 30) -> list:
    """Carga imágenes reales de prueba y las codifica en Base64 JPEG para simular la cámara."""
    test_dir = os.path.join(project_root, 'data', 'detector', 'test', 'images')
    rutas = sorted(glob.glob(os.path.join(test_dir, '*.jpg')))
    if not rutas:
        fallback_dir = os.path.join(project_root, 'data', 'Potato_Particionado', 'test')
        rutas = sorted(glob.glob(os.path.join(fallback_dir, '**', '*.jpg'), recursive=True))

    if not rutas:
        raise FileNotFoundError("No se encontraron imágenes de prueba en data/detector/test/images ni en data/Potato_Particionado/test.")

    frames_b64 = []
    for ruta in rutas[:max_imagenes]:
        with open(ruta, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('utf-8')
            frames_b64.append(b64)
    return frames_b64


def kafka_disponible(bootstrap_servers: str = "localhost:9092") -> bool:
    """Verifica rápidamente por socket TCP si el broker de Kafka está escuchando."""
    try:
        host, port_str = bootstrap_servers.split(",")[0].split(":")
        with socket.create_connection((host.strip(), int(port_str.strip())), timeout=0.8):
            return True
    except Exception:
        return False


def ejecutar_modo_kafka_spark(args, frames_b64: list):
    """
    Ejecuta y monitorea el pipeline real Kafka + Spark Structured Streaming durante args.duration segundos
    a args.fps FPS, midiendo duración de micro-lote (2 s) y consumer lag real en Kafka.
    """
    from kafka import KafkaProducer, KafkaConsumer, TopicPartition
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, from_json, explode, to_date, current_date, coalesce
    from pyspark.sql.types import StringType, StructType, StructField
    from pipeline.streaming_job import detect_and_classify_udf

    print("[MODO KAFKA + SPARK] Broker Kafka detectado. Iniciando productor 5 FPS + Spark Streaming...")

    producer = KafkaProducer(
        bootstrap_servers=args.kafka_server,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    stop_event = threading.Event()
    frames_enviados = {"count": 0}
    lock = threading.Lock()

    def producer_loop():
        intervalo = 1.0 / args.fps
        idx = 0
        while not stop_event.is_set():
            t0 = time.perf_counter()
            payload = {
                "frame_id": f"val_frame_{idx:05d}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "image_b64": frames_b64[idx % len(frames_b64)],
            }
            producer.send(args.input_topic, value=payload)
            with lock:
                frames_enviados["count"] += 1
            idx += 1
            sleep_t = intervalo - (time.perf_counter() - t0)
            if sleep_t > 0:
                time.sleep(sleep_t)

    spark = SparkSession.builder \
        .appName("HotPotato_Validacion_H2_3Min") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    kafka_df = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", args.kafka_server) \
        .option("subscribe", args.input_topic) \
        .option("startingOffsets", "latest") \
        .option("maxOffsetsPerTrigger", 50) \
        .load()

    esquema_entrada = StructType([
        StructField("frame_id", StringType(), True),
        StructField("timestamp", StringType(), True),
        StructField("image_b64", StringType(), True),
    ])

    parsed_df = kafka_df.selectExpr("CAST(value AS STRING)") \
        .select(from_json(col("value"), esquema_entrada).alias("data")) \
        .select("data.*")

    exploded_df = parsed_df.withColumn(
        "detecciones", detect_and_classify_udf(col("image_b64"))
    ).select(
        col("frame_id"),
        col("timestamp"),
        coalesce(to_date(col("timestamp")), current_date()).alias("fecha"),
        explode(col("detecciones")).alias("det"),
    ).select(
        col("frame_id"),
        col("timestamp"),
        col("fecha"),
        col("det.papa_idx").alias("papa_idx"),
        col("det.caja").alias("caja"),
        col("det.resultado_ia").alias("resultado_ia"),
        col("det.confianza").alias("confianza"),
        col("det.accion").alias("accion"),
    )

    parquet_dir = os.path.join(project_root, 'output', 'auditoria_parquet_h2')
    chk_dir = os.path.join(project_root, 'pipeline', 'checkpoints_h2_parquet')

    query = exploded_df.writeStream \
        .format("parquet") \
        .option("path", parquet_dir) \
        .option("checkpointLocation", chk_dir) \
        .partitionBy("fecha", "resultado_ia") \
        .outputMode("append") \
        .trigger(processingTime=f"{args.batch_interval} seconds") \
        .start()

    lag_consumer = KafkaConsumer(bootstrap_servers=args.kafka_server)
    partitions = [TopicPartition(args.input_topic, p) for p in (lag_consumer.partitions_for_topic(args.input_topic) or [0])]

    prod_thread = threading.Thread(target=producer_loop, daemon=True)
    prod_thread.start()

    latencias_ms = []
    lags = []
    batch_ids_vistos = set()
    total_filas_procesadas = 0
    t_inicio = time.perf_counter()

    try:
        while (time.perf_counter() - t_inicio) < args.duration:
            prog = query.lastProgress
            if prog and prog.get("batchId") not in batch_ids_vistos and prog.get("numInputRows", 0) > 0:
                batch_ids_vistos.add(prog["batchId"])
                dur_ms = float(prog.get("batchDuration", 0.0))
                in_rows = int(prog.get("numInputRows", 0))
                total_filas_procesadas += in_rows
                latencias_ms.append(dur_ms)

                # Medición de consumer lag en Kafka
                end_offsets = lag_consumer.end_offsets(partitions)
                total_kafka = sum(end_offsets.values())
                spark_offsets_raw = prog.get("sources", [{}])[0].get("endOffset", "{}")
                try:
                    spark_offsets = json.loads(spark_offsets_raw)
                    topic_offsets = spark_offsets.get(args.input_topic, {})
                    procesado_kafka = sum(int(v) for v in topic_offsets.values())
                    lag_actual = max(0, total_kafka - procesado_kafka)
                except Exception:
                    lag_actual = 0
                lags.append(lag_actual)

                print(
                    f"  [Batch {prog['batchId']:03d}] Frames: {in_rows:2d} | "
                    f"Latencia: {dur_ms:7.1f} ms | Consumer Lag: {lag_actual:3d}"
                )
            time.sleep(0.5)
    finally:
        stop_event.set()
        prod_thread.join(timeout=2.0)
        query.stop()
        producer.flush()
        producer.close()
        lag_consumer.close()
        spark.stop()

    return {
        "modo": "kafka_spark_streaming",
        "latencias_ms": latencias_ms,
        "lags": lags,
        "frames_producidos": frames_enviados["count"],
        "frames_procesados": total_filas_procesadas,
        "detecciones_totales": total_filas_procesadas,
    }


def ejecutar_modo_local_streaming(args, frames_b64: list):
    """
    Ejecuta el flujo continuo de 5 FPS en micro-lotes de 2 segundos usando el mismo
    motor Singleton (YOLO11n + ResNet18 batch + Parquet particionado) cuando Kafka no está activo.
    """
    print("[MODO LOCAL] Broker Kafka apagado en localhost:9092.")
    print(f"             Ejecutando simulación de streaming real a {args.fps} FPS con micro-lotes de {args.batch_interval:.1f}s...")

    # Pre-calentamiento Singleton (YOLO11n + ResNet18 + PyArrow) para medir estado estacionario real
    get_models()
    for _ in range(2):
        _ = inferir_lote_base64(pd.Series(frames_b64[:10]))

    frame_queue: queue.Queue = queue.Queue()
    stop_event = threading.Event()
    frames_producidos = {"count": 0}
    lock = threading.Lock()

    def producer_5fps():
        intervalo = 1.0 / args.fps
        idx = 0
        t_tick = time.perf_counter()
        while not stop_event.is_set():
            frame_queue.put({
                "frame_id": f"frame_{idx:05d}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "image_b64": frames_b64[idx % len(frames_b64)],
            })
            with lock:
                frames_producidos["count"] += 1
            idx += 1
            t_tick += intervalo
            sleep_t = t_tick - time.perf_counter()
            if sleep_t > 0:
                time.sleep(sleep_t)

    parquet_dir = os.path.join(project_root, 'output', 'auditoria_parquet_validacion')
    os.makedirs(parquet_dir, exist_ok=True)

    prod_thread = threading.Thread(target=producer_5fps, daemon=True)
    prod_thread.start()

    latencias_ms = []
    lags = []
    frames_procesados = 0
    detecciones_totales = 0
    n_batches = max(1, int(round(args.duration / args.batch_interval)))
    t_next_trigger = time.perf_counter()

    try:
        for batch_idx in range(1, n_batches + 1):
            # Cadencia fija de micro-lote de 2.0 segundos (igual a Trigger.ProcessingTime)
            t_next_trigger += args.batch_interval
            sleep_ventana = t_next_trigger - time.perf_counter()
            if sleep_ventana > 0:
                time.sleep(sleep_ventana)

            lote = []
            while len(lote) < 50:  # Respeta maxOffsetsPerTrigger = 50
                try:
                    lote.append(frame_queue.get_nowait())
                except queue.Empty:
                    break

            if not lote:
                lags.append(frame_queue.qsize())
                continue

            t_proc_start = time.perf_counter()

            # Inferencia batch YOLO11n + ResNet18 idéntica al pandas_udf
            serie_b64 = pd.Series([item["image_b64"] for item in lote])
            resultados_serie = inferir_lote_base64(serie_b64)

            # Escribir micro-lote en Parquet particionado por fecha y clase
            filas_parquet = []
            for item, dets in zip(lote, resultados_serie):
                fecha_str = item["timestamp"][:10]
                for det in dets:
                    filas_parquet.append({
                        "frame_id": item["frame_id"],
                        "timestamp": item["timestamp"],
                        "fecha": fecha_str,
                        "papa_idx": det["papa_idx"],
                        "resultado_ia": det["resultado_ia"],
                        "confianza": det["confianza"],
                        "accion": det["accion"],
                    })

            if filas_parquet:
                df_out = pd.DataFrame(filas_parquet)
                df_out.to_parquet(
                    parquet_dir,
                    partition_cols=["fecha", "resultado_ia"],
                    engine="pyarrow",
                    index=False,
                )
                detecciones_totales += len(filas_parquet)

            lat_ms = (time.perf_counter() - t_proc_start) * 1000.0
            lag_actual = frame_queue.qsize()

            latencias_ms.append(lat_ms)
            lags.append(lag_actual)
            frames_procesados += len(lote)

            if batch_idx % 5 == 0 or batch_idx == 1 or batch_idx == n_batches:
                print(
                    f"  [Lote {batch_idx:03d}/{n_batches:03d}] Frames: {len(lote):2d} | "
                    f"Papas: {len(filas_parquet):2d} | Latencia: {lat_ms:7.2f} ms | Consumer Lag: {lag_actual}"
                )
    finally:
        stop_event.set()
        prod_thread.join(timeout=2.0)

    return {
        "modo": "local_microbatch_emulacion",
        "latencias_ms": latencias_ms,
        "lags": lags,
        "frames_producidos": frames_producidos["count"],
        "frames_procesados": frames_procesados,
        "detecciones_totales": detecciones_totales,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validación H2 (3 min a 5 FPS) del pipeline HotPotato con micro-lotes de 2 s."
    )
    parser.add_argument("--duration", type=int, default=180, help="Duración de la prueba en segundos (default: 180 = 3 min)")
    parser.add_argument("--fps", type=float, default=5.0, help="Tasa de captura en FPS (default: 5.0)")
    parser.add_argument("--batch-interval", type=float, default=2.0, help="Ventana de micro-lote en segundos (default: 2.0)")
    parser.add_argument("--belt-speed", type=float, default=0.5, help="Velocidad de cinta transportadora en m/s (default: 0.5)")
    parser.add_argument("--kafka-server", default="localhost:9092", help="Dirección del broker Kafka")
    parser.add_argument("--input-topic", default="raw-video-stream", help="Tópico Kafka de entrada")
    parser.add_argument("--local-sim", action="store_true", help="Forzar ejecución en modo local sin conectar a Kafka")
    args = parser.parse_args()

    print("=" * 75)
    print("VALIDACIÓN DE ESTABILIDAD H2 — PIPELINE STREAMING (YOLO11n + ResNet18)")
    print("=" * 75)
    print(f"Duración objetivo : {args.duration} s | Tasa: {args.fps} FPS | Micro-lote: {args.batch_interval:.1f} s")
    print(f"Cinta transportadora: {args.belt_speed:.2f} m/s")
    print("-" * 75)

    frames_b64 = cargar_frames_base64()

    if not args.local_sim and kafka_disponible(args.kafka_server):
        res = ejecutar_modo_kafka_spark(args, frames_b64)
    else:
        res = ejecutar_modo_local_streaming(args, frames_b64)

    latencias = np.array(res["latencias_ms"], dtype=np.float64)
    lags = np.array(res["lags"], dtype=np.int64) if res["lags"] else np.array([0])

    if len(latencias) == 0:
        print("[ERROR] No se registraron micro-lotes procesados.")
        sys.exit(1)

    lat_promedio = float(np.mean(latencias))
    lat_std = float(np.std(latencias))
    lat_p50 = float(np.median(latencias))
    lat_p95 = float(np.percentile(latencias, 95))
    cv_porcentaje = (lat_std / lat_promedio * 100.0) if lat_promedio > 0 else 0.0
    cumple_cv = cv_porcentaje < 15.0

    lag_max = int(np.max(lags))
    lag_final = int(lags[-1])
    sin_acumulacion_lag = (lat_promedio < (args.batch_interval * 1000.0)) and (lag_final <= 10)

    # Presupuesto de tiempo cámara -> expulsor: t_disponible = d / v_cinta
    t_lote_s = args.batch_interval
    t_inf_s = lat_promedio / 1000.0
    t_ciclo_total_s = t_lote_s + t_inf_s
    d_min_m = args.belt_speed * t_ciclo_total_s

    print("\n" + "=" * 75)
    print("📊 REPORTE FINAL DE VALIDACIÓN H2")
    print("=" * 75)
    print(f" Modo ejecutado           : {res['modo']}")
    print(f" Micro-lotes medidos      : {len(latencias)}")
    print(f" Frames producidos/proc.  : {res['frames_producidos']} / {res['frames_procesados']}")
    print(f" Papas totales evaluadas  : {res['detecciones_totales']}")
    print("-" * 75)
    print(" 1. ESTABILIDAD DE LATENCIA POR MICRO-LOTE (Ventana 2.0 s)")
    print(f"    Latencia Promedio     : {lat_promedio:.2f} ms ({t_inf_s:.3f} s)")
    print(f"    Desviación Estándar   : {lat_std:.2f} ms")
    print(f"    Mediana (P50) / P95   : {lat_p50:.2f} ms / {lat_p95:.2f} ms")
    print(f"    Variación (CV = σ/μ)  : {cv_porcentaje:.2f}% -> {'✅ CUMPLE (< 15%)' if cumple_cv else '⚠️ EXCEDE (< 15%)'}")
    print("-" * 75)
    print(" 2. CONSUMER LAG EN KAFKA")
    print(f"    Lag Máximo / Final    : {lag_max} / {lag_final} mensajes")
    print(
        f"    Estado de Cola        : "
        f"{'✅ SIN ACUMULACIÓN DE LAG (latencia << 2000 ms)' if sin_acumulacion_lag else '⚠️ POSIBLE ACUMULACIÓN DE LAG'}"
    )
    print("-" * 75)
    print(f" 3. PRESUPUESTO DE TIEMPO CÁMARA -> EXPULSOR (v_cinta = {args.belt_speed:.2f} m/s)")
    print(f"    Fórmula física        : t_disponible = d / v_cinta")
    print(f"    Tiempo ciclo (2s+inf) : {t_ciclo_total_s:.3f} s")
    print(f"    Distancia mínima (d)  : {d_min_m:.2f} m (para v={args.belt_speed:.2f} m/s)")
    print("    Escenarios de instalación en planta:")
    for d in [1.2, 1.5, 2.0, 2.5]:
        t_disp = d / args.belt_speed
        margen = t_disp - t_ciclo_total_s
        estado = "✅ CUMPLE" if margen > 0 else "❌ INSUFICIENTE"
        print(f"      - d = {d:.1f} m -> t_disponible = {t_disp:.2f} s | Margen = {margen:+.3f} s ({estado})")
    print("=" * 75)

    # Guardar resumen JSON en logs/
    logs_dir = os.path.join(project_root, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    resumen_path = os.path.join(logs_dir, 'validacion_h2_3min.json')
    resumen_json = {
        "modo": res["modo"],
        "duracion_s": args.duration,
        "fps": args.fps,
        "micro_lotes": len(latencias),
        "frames_producidos": res["frames_producidos"],
        "frames_procesados": res["frames_procesados"],
        "detecciones_totales": res["detecciones_totales"],
        "latencia_promedio_ms": round(lat_promedio, 2),
        "latencia_std_ms": round(lat_std, 2),
        "latencia_p50_ms": round(lat_p50, 2),
        "latencia_p95_ms": round(lat_p95, 2),
        "variacion_cv_pct": round(cv_porcentaje, 2),
        "cumple_variacion_15pct": cumple_cv,
        "lag_max": lag_max,
        "lag_final": lag_final,
        "sin_acumulacion_lag": sin_acumulacion_lag,
        "velocidad_cinta_ms": args.belt_speed,
        "tiempo_ciclo_total_s": round(t_ciclo_total_s, 3),
        "distancia_minima_m": round(d_min_m, 3),
    }
    with open(resumen_path, 'w', encoding='utf-8') as f:
        json.dump(resumen_json, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Resumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
