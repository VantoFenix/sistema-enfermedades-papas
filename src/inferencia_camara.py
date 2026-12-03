import os
import sys
import csv
import json
import time
import queue
import socket
import argparse
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from ultralytics import YOLO

# Asegurar que la raíz del proyecto esté en el path para importar módulos
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.modelos.arquitectura import DefectosPapaResNet

CLASES = ["Blackspot Bruising", "Dry Rot", "Healthy Potatoes", "Soft Rot"]
UMBRAL_CONFIANZA = 0.75

COLOR_PASA = (0, 200, 0)        # Verde (BGR)
COLOR_SEPARAR = (0, 0, 235)     # Rojo (BGR)
COLOR_REVISAR = (0, 191, 255)   # Ámbar (BGR)
COLOR_LINEA = (255, 220, 0)     # Cian/Amarillo para línea virtual


class VoiceAlertWorker:
    """
    Trabajador en hilo separado para emitir avisos por voz no bloqueantes con pyttsx3,
    evitando congelar los FPS del pipeline de video.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=10)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
        except Exception as e:
            print(f"[WARN] Motor de voz pyttsx3 no disponible: {e}")
            return

        while not self._stop_event.is_set():
            try:
                mensaje = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if mensaje is None:
                break
            try:
                engine.say(mensaje)
                engine.runAndWait()
            except Exception as e:
                print(f"[WARN] Error al emitir alerta de voz: {e}")
            finally:
                self._queue.task_done()

    def speak_async(self, mensaje: str) -> None:
        """Encola un mensaje sin bloquear el hilo de inferencia."""
        try:
            self._queue.put_nowait(mensaje)
        except queue.Full:
            pass

    def close(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.5)


class KafkaAlertPublisher:
    """Publicador de alertas JSON hacia Apache Kafka con tolerancia si el broker está apagado."""

    def __init__(self, bootstrap_servers: str = "localhost:9092", topic: str = "alertas-eyeccion") -> None:
        self.topic = topic
        self.producer = None
        try:
            host, port_str = bootstrap_servers.split(",")[0].split(":")
            with socket.create_connection((host.strip(), int(port_str.strip())), timeout=0.5):
                pass
            from kafka import KafkaProducer
            self.producer = KafkaProducer(
                bootstrap_servers=bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                request_timeout_ms=1500,
                max_block_ms=1500,
            )
            print(f"[INFO] Productor Kafka conectado a {bootstrap_servers} (tópico '{topic}').")
        except Exception as e:
            print(f"[WARN] Broker Kafka no disponible ({e}). Se continuará en modo local sin Kafka.")
            self.producer = None

    def publicar(self, evento: dict) -> None:
        if self.producer is None:
            return
        try:
            self.producer.send(self.topic, value=evento)
        except Exception as e:
            print(f"[WARN] No se pudo publicar evento en Kafka '{self.topic}': {e}")

    def close(self) -> None:
        if self.producer is not None:
            try:
                self.producer.flush(timeout=1.0)
                self.producer.close(timeout=1.0)
            except Exception:
                pass


def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def determinar_accion(clase: str, confianza: float) -> str:
    if confianza < UMBRAL_CONFIANZA:
        return "revisar"
    if clase == "Healthy Potatoes":
        return "pasa"
    return "separar"


def suprimir_solapadas(xyxy, confs, umbral: float):
    """Elimina cajas duplicadas sobre el mismo tubérculo.

    Recorre las cajas de mayor a menor confianza del detector y descarta
    cualquier caja cuya intersección con una caja ya aceptada cubra más
    de `umbral` del área de la caja más pequeña (caja contenida o casi
    contenida en otra). Devuelve los índices que se conservan.
    """
    orden = np.argsort(-confs)
    conservadas = []
    for i in orden:
        x1, y1, x2, y2 = xyxy[i]
        area_i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        duplicada = False
        for j in conservadas:
            a1, b1, a2, b2 = xyxy[j]
            iw = max(0.0, min(x2, a2) - max(x1, a1))
            ih = max(0.0, min(y2, b2) - max(y1, b1))
            inter = iw * ih
            area_j = max(0.0, a2 - a1) * max(0.0, b2 - b1)
            menor = min(area_i, area_j)
            if menor > 0 and inter / menor > umbral:
                duplicada = True
                break
        if not duplicada:
            conservadas.append(int(i))
    return sorted(conservadas)


def cargar_modelos(detector_path: str, clasificador_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Etapa 1: Detector YOLO11n
    if os.path.exists(detector_path):
        det_source = detector_path
    else:
        fallback_local = os.path.join(project_root, "models", "yolo11n.pt")
        det_source = fallback_local if os.path.exists(fallback_local) else "yolo11n.pt"
        print(f"[WARN] No se encontró {detector_path}. Usando fallback: {det_source}")

    detector = YOLO(det_source)

    # Etapa 2: Clasificador DefectosPapaResNet
    if not os.path.exists(clasificador_path):
        raise FileNotFoundError(f"No se encontró el clasificador en: {clasificador_path}")

    clasificador = DefectosPapaResNet(num_classes=len(CLASES))
    clasificador.load_state_dict(torch.load(clasificador_path, map_location=device, weights_only=True))
    clasificador = clasificador.to(device)
    clasificador.eval()

    print(f"[INFO] Modelos listos en {device} | Detector: {det_source} | Clasificador: {clasificador_path}")
    return detector, clasificador, device


def inicializar_auditoria_csv(csv_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "id", "carril", "clase", "confianza", "accion", "x1", "y1", "x2", "y2"])


def registrar_auditoria(csv_path: str, timestamp: str, track_id: int, carril: int, clase: str, confianza: float, accion: str, caja: list) -> None:
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, track_id, carril, clase, f"{confianza:.4f}", accion, caja[0], caja[1], caja[2], caja[3]])


def run_inference(args) -> None:
    detector, clasificador, device = cargar_modelos(args.detector, args.clasificador)
    transform = get_transforms()

    source = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente de video: {args.source}")

    auditoria_path = os.path.join(project_root, "logs", "auditoria_detecciones.csv")
    inicializar_auditoria_csv(auditoria_path)

    kafka_pub = KafkaAlertPublisher(bootstrap_servers=args.kafka_server, topic=args.topic)
    voice_worker = VoiceAlertWorker()

    # Estado de tracking y suavizado temporal por ID
    prob_buffers = defaultdict(lambda: deque(maxlen=5))
    prev_centroids = {}
    crossed_ids = set()

    contadores = {"pasa": 0, "separar": 0, "revisar": 0}
    fps_suavizado = 0.0

    print("[INFO] Iniciando inferencia en vivo (dos etapas + ByteTrack). Presiona 'q' para salir.")

    try:
        while True:
            t_frame_start = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break

            frame_h, frame_w = frame.shape[:2]
            linea_x = int(frame_w * args.line_pos)

            # 1. Detección + Tracking persistente con ByteTrack
            results = detector.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=args.conf,
                iou=args.iou,
                verbose=False,
            )

            crops_tensors = []
            meta_detecciones = []

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_list = boxes.xyxy.cpu().numpy()
                ids_list = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(xyxy_list)

                # Supresión de cajas duplicadas (caja contenida dentro de otra)
                confs_det = boxes.conf.cpu().numpy()
                keep = suprimir_solapadas(xyxy_list, confs_det, args.solape)
                xyxy_list = xyxy_list[keep]
                ids_list = [ids_list[k] for k in keep]

                for box, track_id in zip(xyxy_list, ids_list):
                    x1, y1, x2, y2 = box.tolist()
                    bx1 = max(0, min(frame_w, int(round(x1))))
                    by1 = max(0, min(frame_h, int(round(y1))))
                    bx2 = max(0, min(frame_w, int(round(x2))))
                    by2 = max(0, min(frame_h, int(round(y2))))
                    if bx2 <= bx1 or by2 <= by1:
                        continue

                    # Recorte con padding del 10% para preservar contexto de borde del tubérculo
                    bw = x2 - x1
                    bh = y2 - y1
                    cx1 = max(0, int(round(x1 - bw * 0.10)))
                    cy1 = max(0, int(round(y1 - bh * 0.10)))
                    cx2 = min(frame_w, int(round(x2 + bw * 0.10)))
                    cy2 = min(frame_h, int(round(y2 + bh * 0.10)))

                    crop_bgr = frame[cy1:cy2, cx1:cx2]
                    if crop_bgr.size == 0:
                        continue

                    crop_rgb = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
                    crops_tensors.append(transform(crop_rgb))
                    meta_detecciones.append({
                        "id": track_id,
                        "caja": [bx1, by1, bx2, by2],
                    })

            # 2. Clasificación en lote (batch) de todas las papas detectadas en el frame
            if crops_tensors:
                batch_tensor = torch.stack(crops_tensors, dim=0).to(device)
                with torch.no_grad():
                    logits = clasificador(batch_tensor)
                    probs_batch = F.softmax(logits, dim=1).cpu().numpy()

                for idx, meta in enumerate(meta_detecciones):
                    track_id = meta["id"]
                    bx1, by1, bx2, by2 = meta["caja"]
                    probs_frame = probs_batch[idx]

                    if track_id is not None:
                        prob_buffers[track_id].append(probs_frame)
                        probs_final = np.mean(prob_buffers[track_id], axis=0)
                    else:
                        probs_final = probs_frame

                    pred_idx = int(np.argmax(probs_final))
                    clase = CLASES[pred_idx]
                    confianza = float(probs_final[pred_idx])
                    accion = determinar_accion(clase, confianza)

                    # Centroide y carril (división en 3 carriles horizontales sobre la banda)
                    cx_cent = (bx1 + bx2) // 2
                    cy_cent = (by1 + by2) // 2
                    carril = min(3, max(1, int(cy_cent / max(1, frame_h / 3.0)) + 1))

                    # 3. Evaluación de cruce de línea virtual (expulsor neumático) por primera vez
                    if track_id is not None:
                        prev_c = prev_centroids.get(track_id)
                        cruzo_ahora = (
                            prev_c is not None
                            and ((prev_c[0] < linea_x <= cx_cent) or (prev_c[0] > linea_x >= cx_cent))
                        )
                        prev_centroids[track_id] = (cx_cent, cy_cent)

                        if cruzo_ahora and track_id not in crossed_ids:
                            crossed_ids.add(track_id)
                            contadores[accion] += 1
                            ts_iso = datetime.now(timezone.utc).isoformat()

                            # Registrar auditoría de TODAS las papas al cruzar la línea
                            registrar_auditoria(
                                auditoria_path, ts_iso, track_id, carril, clase, confianza, accion, [bx1, by1, bx2, by2]
                            )

                            # Si el veredicto es 'separar', publicar en Kafka y emitir alerta por voz
                            if accion == "separar":
                                evento_kafka = {
                                    "id": track_id,
                                    "carril": carril,
                                    "clase": clase,
                                    "confianza": round(confianza, 4),
                                    "timestamp": ts_iso,
                                }
                                kafka_pub.publicar(evento_kafka)
                                voice_worker.speak_async(f"Alerta carril {carril}, {clase}")

                    # 4. Dibujo de caja y etiqueta según veredicto
                    if accion == "pasa":
                        color = COLOR_PASA
                        etiqueta = f"ID:{track_id} PASA ({confianza * 100:.1f}%)"
                    elif accion == "separar":
                        color = COLOR_SEPARAR
                        etiqueta = f"ID:{track_id} SEPARAR: {clase} ({confianza * 100:.1f}%)"
                    else:
                        color = COLOR_REVISAR
                        etiqueta = f"ID:{track_id} REVISAR ({confianza * 100:.1f}%)"

                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)
                    cv2.circle(frame, (cx_cent, cy_cent), 4, color, -1)

                    (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    cv2.rectangle(frame, (bx1, max(0, by1 - th - 10)), (bx1 + tw + 8, by1), color, -1)
                    cv2.putText(
                        frame,
                        etiqueta,
                        (bx1 + 4, max(th + 2, by1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )

            # 5. Dibujar línea virtual de expulsión neumática y HUD de telemetría
            cv2.line(frame, (linea_x, 0), (linea_x, frame_h), COLOR_LINEA, 2)
            cv2.putText(
                frame,
                "EXPULSOR NEUMATICO",
                (max(10, linea_x - 90), 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLOR_LINEA,
                2,
            )

            dt = max(1e-6, time.perf_counter() - t_frame_start)
            fps_actual = 1.0 / dt
            fps_suavizado = fps_actual if fps_suavizado == 0.0 else (0.9 * fps_suavizado + 0.1 * fps_actual)

            hud_texto = (
                f"FPS: {fps_suavizado:5.1f} | "
                f"Sanas: {contadores['pasa']} | "
                f"Separadas: {contadores['separar']} | "
                f"Revision: {contadores['revisar']}"
            )
            cv2.rectangle(frame, (8, frame_h - 38), (min(frame_w - 8, 660), frame_h - 8), (15, 23, 42), -1)
            cv2.putText(
                frame,
                hud_texto,
                (16, frame_h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (240, 240, 240),
                2,
            )

            if not args.headless:
                cv2.imshow("HotPotato - Inspeccion en Vivo (YOLO11n + ResNet18)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        kafka_pub.close()
        voice_worker.close()
        print(f"[INFO] Auditoría registrada en: {auditoria_path}")
        print(f"[INFO] Totales -> Sanas: {contadores['pasa']}, Separadas: {contadores['separar']}, Revisar: {contadores['revisar']}")


def main():
    default_detector = os.path.join(project_root, "models", "detector_papa.pt")
    default_clasificador = os.path.join(project_root, "models", "defectos_v1.pt")

    parser = argparse.ArgumentParser(
        description="Inferencia en vivo en dos etapas (YOLO11n + ByteTrack + ResNet18) para HotPotato."
    )
    parser.add_argument("--source", default="0", help="Índice de webcam (ej. 0) o ruta a archivo .mp4")
    parser.add_argument("--detector", default=default_detector, help="Ruta a pesos YOLO11n (.pt)")
    parser.add_argument("--clasificador", default=default_clasificador, help="Ruta a pesos ResNet18 (.pt)")
    parser.add_argument("--conf", type=float, default=0.5, help="Umbral de confianza del detector YOLO")
    parser.add_argument("--iou", type=float, default=0.4, help="Umbral IoU del NMS de YOLO (menor = menos cajas superpuestas)")
    parser.add_argument("--solape", type=float, default=0.6, help="Fracción de la caja menor cubierta por otra a partir de la cual se descarta como duplicada")
    parser.add_argument("--line-pos", type=float, default=0.60, help="Posición horizontal relativa de la línea virtual (0-1)")
    parser.add_argument("--kafka-server", default="localhost:9092", help="Dirección bootstrap del broker Kafka")
    parser.add_argument("--topic", default="alertas-eyeccion", help="Tópico Kafka de alertas")
    parser.add_argument("--headless", action="store_true", help="Ejecutar sin ventana GUI (útil para pruebas automatizadas)")
    args = parser.parse_args()

    run_inference(args)


if __name__ == "__main__":
    main()