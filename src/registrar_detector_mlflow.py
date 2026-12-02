import os
import sys
import math
import argparse
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient


class YOLODetectorWrapper(mlflow.pyfunc.PythonModel):
    """Wrapper pyfunc ligero para almacenar los pesos .pt de YOLO11n en MLflow Model Registry."""

    def load_context(self, context):
        from ultralytics import YOLO
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input):
        return self.model.predict(model_input, conf=0.5, verbose=False)


def main():
    parser = argparse.ArgumentParser(
        description="Valida mAP50 >= 0.90 y registra el detector YOLO11n en MLflow Model Registry con alias @production."
    )
    parser.add_argument("--weights", required=True, help="Ruta al archivo de pesos entrenados (.pt), ej. models/detector_papa.pt")
    parser.add_argument("--map50", type=float, required=True, help="Métrica mAP@0.50 obtenida en validación/test")
    parser.add_argument("--experiment", default="HotPotato_Detector_YOLO11n", help="Nombre del experimento MLflow")
    parser.add_argument("--model-name", default="HotPotato-YOLOv11n-Detector", help="Nombre en MLflow Model Registry")
    parser.add_argument("--alias", default="production", help="Alias asignado a la versión registrada")
    args = parser.parse_args()

    weights_path = os.path.abspath(args.weights)
    if not os.path.exists(weights_path):
        print(f"[ERROR] No se encontró el archivo de pesos: {weights_path}")
        sys.exit(1)

    # Regla de calidad obligatoria
    if not math.isfinite(args.map50) or args.map50 < 0.90:
        print(f"[RECHAZADO] mAP50={args.map50:.4f} es menor al umbral mínimo requerido (0.90). No se registra el modelo.")
        sys.exit(1)

    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=f"YOLO11n_papa_map50_{args.map50:.4f}") as run:
        mlflow.log_params({
            "architecture": "YOLO11n",
            "nc": 1,
            "classes": "['papa']",
            "weights_filename": os.path.basename(weights_path),
        })
        mlflow.log_metric("mAP50", args.map50)

        # Registrar artefacto pyfunc que empaqueta el .pt para resolución vía models:/...@production
        model_info = mlflow.pyfunc.log_model(
            name="detector_model",
            python_model=YOLODetectorWrapper(),
            artifacts={"weights": weights_path},
            registered_model_name=args.model_name,
        )

        version_num = model_info.registered_model_version
        client = MlflowClient()
        if version_num is None:
            mv = client.register_model(model_uri=f"runs:/{run.info.run_id}/detector_model", name=args.model_name)
            version_num = mv.version

        client.set_registered_model_alias(
            name=args.model_name,
            alias=args.alias,
            version=str(version_num),
        )

        print(f"[OK] Modelo '{args.model_name}' v{version_num} registrado con alias '@{args.alias}' (mAP50={args.map50:.4f}).")
        print(f"     URI de resolución: models:/{args.model_name}@{args.alias}")


if __name__ == "__main__":
    main()
