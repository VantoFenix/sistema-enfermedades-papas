# Arquitectura y Flujo de Trabajo — HotPotato (Dos Etapas: YOLO11n + ResNet18)

Este documento resume la arquitectura técnica actual del sistema **HotPotato** para la detección y diagnóstico de defectos en tubérculos de papa sobre banda transportadora.

## 1. Arquitectura de Inferencia en Dos Etapas

El sistema desacopla la **localización espacial** del **diagnóstico fitosanitario** para evitar que el clasificador aprenda sesgos del fondo (banda transportadora, iluminación o manos):

1. **Etapa 1 — Detección de Tubérculo (`YOLO11n`, 1 clase `'papa'`):**
   - **Ubicación:** `src/modelos/etapa1_yolo/`
   - **Función:** Recibe el fotograma completo de la cámara o video, localiza cada tubérculo de papa mediante *bounding boxes* de una sola clase (`papa`) y recorta matemáticamente la región de interés (ROI).
2. **Etapa 2 — Clasificación de Defectos (`DefectosPapaResNet` / ResNet18, 4 clases):**
   - **Ubicación:** `src/modelos/arquitectura.py` y pesos en `models/defectos_v1.pt`
   - **Función:** Analiza el recorte del tubérculo redimensionado a `224×224` y clasifica su estado en una de 4 clases:
     - `Blackspot Bruising` (Mancha negra por golpe o presión)
     - `Dry Rot` (Pudrición seca)
     - `Healthy Potatoes` (Tubérculo sano)
     - `Soft Rot` (Pudrición blanda bacteriana)
   - **Diseño de Transfer Learning:** Backbone `ResNet18` preentrenado en ImageNet con bloques `1–3` congelados, `layer4` descongelada y cabeza clasificadora `Linear(512→256) → ReLU → Dropout(0.3) → Linear(256→4)`.

## 2. Datos, Preprocesamiento y Baseline Clásico

- **Dataset y Partición (`src/datos/particion.py`):** 3,500 imágenes RGB (Potato Dataset, Mendeley Data) particionadas de forma estratificada en `70% train / 15% val / 15% test` con semilla fija `seed=42`.
- **Análisis de Señales (`notebooks/01_eda.ipynb`, `notebooks/02_preprocesamiento_senales.ipynb`):** Auditoría de desbalance, verificación MD5, análisis espectral FFT 2D, ecualización CLAHE y extracción de descriptores `HOG + HSV` con segmentación Otsu (`src/datos/features.py`).
- **Baseline Clásico (`notebooks/03_baseline_clasico.ipynb`):** Pipeline `StandardScaler + SVC(kernel='rbf')` optimizado con `GridSearchCV`.

## 3. Experimentación, Pipeline y Despliegue MLOps

- **Tracking y Model Registry (`src/entrenar_mlflow.py`):** Comparación de corridas en MLflow (`HotPotato_Defect_Classification`) y registro del modelo ganador `HotPotato-ResNet18`.
- **Streaming a Escala (`pipeline/streaming_job.py`, `src/pipeline_streaming.py`):** Ingesta desde Apache Kafka (`raw-video-stream`) hacia Spark Structured Streaming con `@pandas_udf` vectorizada, patrón Singleton (`get_model()`), `maxOffsetsPerTrigger=50` y `checkpointLocation` en `pipeline/checkpoints_kafka/`.
- **Servicio REST y Contenerización (`servicio/main.py`, `Dockerfile`):** API FastAPI (`/health`, `/predict`) empaquetada sobre `python:3.11-slim` con PyTorch CPU y CORS habilitado para el dashboard React + Vite (`frontend/`).
