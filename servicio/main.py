import io
import os
import sys
from contextlib import asynccontextmanager
from typing import Dict, Any, List

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from ultralytics import YOLO

# Asegurar importación de src desde la raíz del proyecto
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.modelos.arquitectura import DefectosPapaResNet

# Clases en orden alfabético de ImageFolder
CLASES = ['Blackspot Bruising', 'Dry Rot', 'Healthy Potatoes', 'Soft Rot']
UMBRAL_CONFIANZA = 0.75

# Estado global de la aplicación (Singleton en memoria)
app_state: Dict[str, Any] = {}


def get_transforms():
    """Transformaciones estándar de preprocesamiento e inferencia de ImageNet."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def determinar_accion(clase: str, confianza: float) -> str:
    """Determina la acción en banda transportadora según regla de negocio y Sec. 9.2.c."""
    if confianza < UMBRAL_CONFIANZA:
        return "revisar"
    if clase == "Healthy Potatoes":
        return "pasa"
    return "separar"


def _resolver_ruta_modelo(env_var: str, filename: str) -> str:
    """Resuelve la ruta de pesos priorizando variable de entorno, carpeta local models/ y Docker /app/models/."""
    ruta_env = os.getenv(env_var)
    if ruta_env and os.path.exists(ruta_env):
        return ruta_env

    ruta_local = os.path.join(project_root, "models", filename)
    if os.path.exists(ruta_local):
        return ruta_local

    ruta_docker = os.path.join("/app/models", filename)
    if os.path.exists(ruta_docker):
        return ruta_docker

    return ruta_local


def _resolver_detector_mlflow(uri: str = "models:/HotPotato-YOLOv11n-Detector@production"):
    """Intenta resolver los pesos .pt del detector desde MLflow Model Registry."""
    try:
        import mlflow
        local_artifact_dir = mlflow.artifacts.download_artifacts(artifact_uri=uri)
        if os.path.isfile(local_artifact_dir) and local_artifact_dir.endswith(".pt"):
            return local_artifact_dir
        for root, _, files in os.walk(local_artifact_dir):
            for f in sorted(files):
                if f.endswith(".pt"):
                    return os.path.join(root, f)
    except Exception:
        return None
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ciclo de vida de la aplicación: carga ambos modelos una sola vez al iniciar (Singleton)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Cargar Clasificador ResNet18 (Etapa 2)
    model_path = _resolver_ruta_modelo("MODEL_PATH", "defectos_v1.pt")
    print(f"[INFO] Inicializando clasificador. Dispositivo: {device} | Ruta: {model_path}")

    modelo = DefectosPapaResNet(num_classes=len(CLASES))
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        modelo.load_state_dict(checkpoint)
        modelo = modelo.to(device)
        modelo.eval()
        app_state["model"] = modelo
        app_state["model_loaded"] = True
        print("[INFO] Clasificador ResNet18 cargado exitosamente en modo eval.")
    else:
        print(f"[WARN] No se encontró el archivo de pesos del clasificador en {model_path}.")
        app_state["model"] = None
        app_state["model_loaded"] = False

    # 2. Cargar Detector YOLO11n (Etapa 1)
    # Prioridad: 1) MLflow Model Registry @production -> 2) models/detector_papa.pt -> 3) yolo11n.pt
    mlflow_uri = "models:/HotPotato-YOLOv11n-Detector@production"
    mlflow_weights = _resolver_detector_mlflow(mlflow_uri)
    detector_path = _resolver_ruta_modelo("DETECTOR_PATH", "detector_papa.pt")

    if mlflow_weights and os.path.exists(mlflow_weights):
        detector_source = mlflow_weights
        detector_version = mlflow_uri
    elif os.path.exists(detector_path):
        detector_source = detector_path
        detector_version = "detector_papa.pt"
    else:
        fallback_local = os.path.join(project_root, "models", "yolo11n.pt")
        detector_source = fallback_local if os.path.exists(fallback_local) else "yolo11n.pt"
        detector_version = "yolo11n.pt (fallback)"

    try:
        print(f"[INFO] Inicializando detector YOLO11n desde: {detector_source}")
        detector = YOLO(detector_source)
        app_state["detector"] = detector
        app_state["detector_loaded"] = True
        app_state["detector_version"] = detector_version
        print(f"[INFO] Detector YOLO cargado exitosamente ({detector_version}).")
    except Exception as e:
        print(f"[WARN] No se pudo cargar el detector YOLO ({detector_source}): {e}")
        app_state["detector"] = None
        app_state["detector_loaded"] = False
        app_state["detector_version"] = "no_cargado"

    app_state["device"] = device
    app_state["transform"] = get_transforms()

    yield

    app_state.clear()
    print("[INFO] Servicio detenido y recursos liberados.")


app = FastAPI(
    title="HotPotato - API de Diagnóstico de Tubérculos de Papa",
    description="API REST de dos etapas (YOLO11n + ResNet18) para detección y diagnóstico de defectos en papas",
    version="2.0.0",
    lifespan=lifespan
)

# Configuración de CORS para integración con clientes web y dashboards
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Endpoint de monitoreo y health check de ambos modelos."""
    return {
        "status": "ok",
        "model": "HotPotato-ResNet18",
        "version": "1",
        "detector": {
            "loaded": app_state.get("detector_loaded", False),
            "model": "HotPotato-YOLO11n",
            "version": app_state.get("detector_version", "no_cargado"),
        },
        "clasificador": {
            "loaded": app_state.get("model_loaded", False),
            "model": "HotPotato-ResNet18",
            "version": "1",
        },
    }


@app.post("/predict", status_code=status.HTTP_200_OK)
async def predict(file: UploadFile = File(...)):
    """
    Recibe una imagen (JPEG/PNG), aplica transformaciones estándar de ImageNet
    y devuelve la predicción con el desglose de probabilidades por clase.
    """
    if not app_state.get("model_loaded", False) or app_state.get("model") is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo predictivo no se encuentra cargado en memoria."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Error al decodificar la imagen: {str(e)}"
        )

    transform = app_state["transform"]
    device = app_state["device"]
    modelo = app_state["model"]

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = modelo(input_tensor)
        probs = F.softmax(outputs, dim=1).squeeze(0)
        conf, pred_idx = torch.max(probs, dim=0)

    clase_predicha = CLASES[pred_idx.item()]
    confianza = float(conf.item())
    probabilidades = {clase: float(probs[i].item()) for i, clase in enumerate(CLASES)}

    return {
        "clase_predicha": clase_predicha,
        "confianza": round(confianza, 4),
        "probabilidades": {k: round(v, 4) for k, v in probabilidades.items()},
        "modelo_version": "HotPotato-ResNet18:v1"
    }


@app.post("/detect", status_code=status.HTTP_200_OK)
async def detect(file: UploadFile = File(...)) -> List[Dict[str, Any]]:
    """
    Endpoint de dos etapas (YOLO11n + ResNet18 en batch):
    1. Detecta todas las papas en la imagen con YOLO (conf=0.62, iou=0.45).
    2. Recorta cada caja con padding del 10% en formato RGB.
    3. Clasifica todos los recortes en un único lote (batch) con DefectosPapaResNet.
    """
    if not app_state.get("detector_loaded", False) or app_state.get("detector") is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El detector YOLO11n no se encuentra cargado en memoria."
        )
    if not app_state.get("model_loaded", False) or app_state.get("model") is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El clasificador ResNet18 no se encuentra cargado en memoria."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Error al decodificar la imagen: {str(e)}"
        )

    img_w, img_h = image.size
    detector = app_state["detector"]
    modelo = app_state["model"]
    transform = app_state["transform"]
    device = app_state["device"]

    # 1. Detección multi-objeto con YOLO11n
    yolo_results = detector.predict(source=image, conf=0.62, iou=0.45, verbose=False)
    if not yolo_results or yolo_results[0].boxes is None or len(yolo_results[0].boxes) == 0:
        return []

    boxes_xyxy = yolo_results[0].boxes.xyxy.cpu().numpy()

    cajas_originales = []
    crop_tensors = []

    # 2. Recorte con margen (padding) del 10%
    for box in boxes_xyxy:
        x1, y1, x2, y2 = box.tolist()
        bx1 = max(0, min(img_w, int(round(x1))))
        by1 = max(0, min(img_h, int(round(y1))))
        bx2 = max(0, min(img_w, int(round(x2))))
        by2 = max(0, min(img_h, int(round(y2))))
        if bx2 <= bx1 or by2 <= by1:
            continue

        bw = bx2 - bx1
        bh = by2 - by1
        area_ratio = (bw * bh) / (img_w * img_h)
        if (
            area_ratio < 0.008
            or area_ratio > 0.85
            or bw / bh > 3.5
            or bh / bw > 3.5
        ):
            continue

        pad_x = bw * 0.10
        pad_y = bh * 0.10

        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(img_w, int(round(x2 + pad_x)))
        cy2 = min(img_h, int(round(y2 + pad_y)))

        crop_rgb = image.crop((cx1, cy1, cx2, cy2))
        crop_tensors.append(transform(crop_rgb))
        cajas_originales.append([bx1, by1, bx2, by2])

    if not crop_tensors:
        return []

    # 3. Clasificación en un solo lote (batch)
    batch_tensor = torch.stack(crop_tensors, dim=0).to(device)
    with torch.no_grad():
        outputs = modelo(batch_tensor)
        probs_batch = F.softmax(outputs, dim=1)
        confs, pred_idxs = torch.max(probs_batch, dim=1)

    detecciones: List[Dict[str, Any]] = []
    for i, caja in enumerate(cajas_originales):
        clase = CLASES[int(pred_idxs[i].item())]
        confianza = float(confs[i].item())
        detecciones.append({
            "caja": caja,
            "clase": clase,
            "confianza": round(confianza, 4),
            "accion": determinar_accion(clase, confianza),
        })

    return detecciones
