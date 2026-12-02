import os
import sys
import io
import base64
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    pandas_udf,
    col,
    from_json,
    explode,
    to_date,
    current_date,
    coalesce,
)
from pyspark.sql.types import (
    StringType,
    StructType,
    StructField,
    ArrayType,
    IntegerType,
    FloatType,
)
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from ultralytics import YOLO

# Asegurar que la raíz del proyecto esté disponible para los ejecutores
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.modelos.arquitectura import DefectosPapaResNet

CLASES = ['Blackspot Bruising', 'Dry Rot', 'Healthy Potatoes', 'Soft Rot']
UMBRAL_CONFIANZA = 0.75

DETECCION_STRUCT = StructType([
    StructField("papa_idx", IntegerType(), True),
    StructField("caja", ArrayType(IntegerType()), True),
    StructField("resultado_ia", StringType(), True),
    StructField("confianza", FloatType(), True),
    StructField("accion", StringType(), True),
])
DETECCION_SCHEMA = ArrayType(DETECCION_STRUCT)

# ---------------------------------------------------------
# 1. Patrón Singleton Dual (YOLO11n + ResNet18) por Ejecutor
# ---------------------------------------------------------
_detector = None
_clasificador = None
_device = None
_transform = None


def determinar_accion(clase: str, confianza: float) -> str:
    """Determina la acción de eyección según regla de negocio y umbral del 75%."""
    if confianza < UMBRAL_CONFIANZA:
        return "revisar"
    if clase == "Healthy Potatoes":
        return "pasa"
    return "separar"


def get_models():
    """
    Singleton por ejecutor/worker de Spark.
    Carga una sola vez YOLO11n (Etapa 1) y DefectosPapaResNet (Etapa 2).
    """
    global _detector, _clasificador, _device, _transform

    if _detector is None or _clasificador is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Etapa 1: Detector YOLO11n
        det_path = os.path.join(project_root, 'models', 'detector_papa.pt')
        if not os.path.exists(det_path):
            fallback_local = os.path.join(project_root, 'models', 'yolo11n.pt')
            det_path = fallback_local if os.path.exists(fallback_local) else 'yolo11n.pt'
        _detector = YOLO(det_path)

        # Etapa 2: Clasificador ResNet18
        cls_path = os.path.join(project_root, 'models', 'defectos_v1.pt')
        _clasificador = DefectosPapaResNet(num_classes=len(CLASES))
        _clasificador.load_state_dict(torch.load(cls_path, map_location=_device, weights_only=True))
        _clasificador = _clasificador.to(_device)
        _clasificador.eval()

        _transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    return _detector, _clasificador, _device, _transform


def _decodificar_base64_rgb(b64_str: str) -> Image.Image:
    """Decodifica una cadena Base64 (con o sin prefijo data URI) a imagen PIL RGB."""
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def inferir_lote_base64(image_b64_series: pd.Series) -> pd.Series:
    """
    Ejecuta detección multi-papa (YOLO11n) + clasificación en un único lote (ResNet18)
    sobre una serie de frames en Base64.
    """
    detector, clasificador, device, transform = get_models()

    n_frames = len(image_b64_series)
    resultados_por_frame = [[] for _ in range(n_frames)]

    valid_frame_indices = []
    valid_images = []

    for i, b64_val in enumerate(image_b64_series):
        if not b64_val or not isinstance(b64_val, str):
            continue
        try:
            pil_img = _decodificar_base64_rgb(b64_val)
            valid_images.append(pil_img)
            valid_frame_indices.append(i)
        except Exception:
            # Tolerancia a fallos ante frames corruptos en Kafka
            continue

    if not valid_images:
        return pd.Series(resultados_por_frame)

    # 1. Detección YOLO en lote sobre todos los frames válidos del micro-lote
    yolo_outputs = detector.predict(source=valid_images, conf=0.5, verbose=False)

    crop_tensors = []
    crop_metadata = []

    for batch_img_idx, yolo_res in enumerate(yolo_outputs):
        orig_frame_idx = valid_frame_indices[batch_img_idx]
        pil_img = valid_images[batch_img_idx]
        img_w, img_h = pil_img.size

        if yolo_res.boxes is None or len(yolo_res.boxes) == 0:
            continue

        boxes_xyxy = yolo_res.boxes.xyxy.cpu().numpy()
        for papa_idx, box in enumerate(boxes_xyxy):
            x1, y1, x2, y2 = box.tolist()
            bx1 = max(0, min(img_w, int(round(x1))))
            by1 = max(0, min(img_h, int(round(y1))))
            bx2 = max(0, min(img_w, int(round(x2))))
            by2 = max(0, min(img_h, int(round(y2))))
            if bx2 <= bx1 or by2 <= by1:
                continue

            # Padding del 10% alrededor del tubérculo
            bw = x2 - x1
            bh = y2 - y1
            cx1 = max(0, int(round(x1 - bw * 0.10)))
            cy1 = max(0, int(round(y1 - bh * 0.10)))
            cx2 = min(img_w, int(round(x2 + bw * 0.10)))
            cy2 = min(img_h, int(round(y2 + bh * 0.10)))

            crop_rgb = pil_img.crop((cx1, cy1, cx2, cy2))
            crop_tensors.append(transform(crop_rgb))
            crop_metadata.append({
                "frame_idx": orig_frame_idx,
                "papa_idx": papa_idx,
                "caja": [bx1, by1, bx2, by2],
            })

    # 2. Clasificación en un único lote matricial (M, 3, 224, 224) con ResNet18
    if crop_tensors:
        batch_tensor = torch.stack(crop_tensors, dim=0).to(device)
        with torch.no_grad():
            logits = clasificador(batch_tensor)
            probs_batch = F.softmax(logits, dim=1)
            confs, pred_idxs = torch.max(probs_batch, dim=1)

        for m_idx, meta in enumerate(crop_metadata):
            clase = CLASES[int(pred_idxs[m_idx].item())]
            conf = float(confs[m_idx].item())
            resultados_por_frame[meta["frame_idx"]].append({
                "papa_idx": int(meta["papa_idx"]),
                "caja": meta["caja"],
                "resultado_ia": clase,
                "confianza": round(conf, 4),
                "accion": determinar_accion(clase, conf),
            })

    return pd.Series(resultados_por_frame)


# ---------------------------------------------------------
# 2. Inferencia Distribuida con Pandas UDF Vectorizada (Batch)
# ---------------------------------------------------------
@pandas_udf(DETECCION_SCHEMA)
def detect_and_classify_udf(image_b64_series: pd.Series) -> pd.Series:
    """
    Recibe un lote de frames Base64 desde Kafka, detecta todas las papas con YOLO11n
    y clasifica todos los recortes en un solo batch con DefectosPapaResNet.
    """
    return inferir_lote_base64(image_b64_series)


def main():
    # ---------------------------------------------------------
    # 3. Inicialización de SparkSession
    # ---------------------------------------------------------
    # Ejecución recomendada:
    # spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0 pipeline/streaming_job.py
    spark = SparkSession.builder \
        .appName("HotPotato_TwoStage_Streaming_Pipeline") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    print("\n--- Iniciando Spark Structured Streaming (YOLO11n + ResNet18 Batch) ---")

    # ---------------------------------------------------------
    # 4. Lectura de Stream (Kafka Source - Frames en Base64)
    # ---------------------------------------------------------
    kafka_df = spark.readStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", "localhost:9092") \
        .option("subscribe", "raw-video-stream") \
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

    # ---------------------------------------------------------
    # 5. Procesamiento: Detección + Clasificación + Explosión por Papa
    # ---------------------------------------------------------
    detected_df = parsed_df.withColumn(
        "detecciones",
        detect_and_classify_udf(col("image_b64")),
    )

    exploded_df = detected_df.select(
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

    # ---------------------------------------------------------
    # 6. Sink 1: Publicación de alertas por papa detectada a Kafka
    # ---------------------------------------------------------
    kafka_out_df = exploded_df.selectExpr(
        "CAST(frame_id AS STRING) AS key",
        "to_json(struct(frame_id, timestamp, fecha, papa_idx, caja, resultado_ia, confianza, accion)) AS value",
    )

    checkpoint_kafka = os.path.join(project_root, 'pipeline', 'checkpoints_kafka')
    query_kafka = kafka_out_df.writeStream \
        .format("kafka") \
        .option("kafka.bootstrap.servers", "localhost:9092") \
        .option("topic", "alertas-eyeccion") \
        .option("checkpointLocation", checkpoint_kafka) \
        .trigger(processingTime='2 seconds') \
        .start()

    # ---------------------------------------------------------
    # 7. Sink 2: Almacenamiento columnar Parquet particionado por fecha y clase
    # ---------------------------------------------------------
    parquet_dir = os.path.join(project_root, 'output', 'auditoria_parquet')
    checkpoint_parquet = os.path.join(project_root, 'pipeline', 'checkpoints_parquet')

    query_parquet = exploded_df.writeStream \
        .format("parquet") \
        .option("path", parquet_dir) \
        .option("checkpointLocation", checkpoint_parquet) \
        .partitionBy("fecha", "resultado_ia") \
        .outputMode("append") \
        .trigger(processingTime='2 seconds') \
        .start()

    print("Stream activo:")
    print("  - Source : Kafka 'raw-video-stream' (Base64, maxOffsetsPerTrigger=50)")
    print("  - Sink 1 : Kafka 'alertas-eyeccion' (alertas por papa detectada)")
    print(f"  - Sink 2 : Parquet particionado en '{parquet_dir}' (fecha, resultado_ia)")

    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
