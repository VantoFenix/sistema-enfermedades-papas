# Modelos Entrenados (`models/`)

Esta carpeta es el repositorio central donde se depositan los puntos de control (*checkpoints*) y pesos exportados durante los ciclos de entrenamiento. Los archivos binarios (`.pt`, `.pth`, `.onnx`) **no se suben a Git** (`.gitignore` excluye `models/*` conservando únicamente este `README.md`).

## Artefactos del Sistema de Dos Etapas

- **`defectos_v1.pt`** *(Etapa 2 — Clasificador ResNet18)*: Pesos de la arquitectura `DefectosPapaResNet` (`src/modelos/arquitectura.py`) para las 4 clases diagnósticas (`Blackspot Bruising`, `Dry Rot`, `Healthy Potatoes`, `Soft Rot`). Es levantado por la API FastAPI (`servicio/main.py`) y el pipeline de streaming (`pipeline/streaming_job.py`).
- **Detector `YOLO11n` (`src/modelos/etapa1_yolo/`)**: Pesos del detector de 1 clase (`'papa'`) entrenado sobre `data/detector/data.yaml`.

## Cómo Regenerar los Pesos y `mlruns/` / `mlflow.db`

Las carpetas locales de seguimiento de experimentos (`mlruns/` y `mlflow.db`) tampoco se incluyen en GitHub. Para regenerar el tracking de MLflow, el Model Registry (`HotPotato-ResNet18`) y los pesos óptimos `models/defectos_v1.pt` desde cero:

1. Asegúrate de haber generado la partición estratificada en `data/Potato_Particionado` (`seed=42`, ver `data/README.md`).
2. Ejecuta el entrenamiento comparativo de 4 corridas con MLflow:
   ```bash
   python src/entrenar_mlflow.py
   ```
   Esto recreará `mlflow.db` y `mlruns/` con las 4 corridas en el experimento `"HotPotato_Defect_Classification"`, copiará los mejores pesos a `models/defectos_v1.pt` y registrará el modelo `"HotPotato-ResNet18"` en el Model Registry.
3. Para inspeccionar las métricas y artefactos en la interfaz web:
   ```bash
   mlflow ui --port 5000
   ```
