"""
Entrena el detector YOLO11n de una sola clase ('papa') y registra la corrida en MLflow.

Etapa 1 del sistema de dos etapas: YOLO11n localiza cada tubérculo y la ResNet18
(models/defectos_v1.pt) clasifica el recorte. Este script solo entrena la etapa 1.

Uso típico (desde la raíz del repo):
    # 0) Prueba rápida con las cajas Otsu (1 papa por imagen) para verificar que todo corre
    python src/entrenar_detector.py --data data/detector_otsu/data.yaml --epochs 3 --name prueba_otsu

    # 1) Entrenamiento final con las composiciones multi-papa
    python src/entrenar_detector.py

    # 2) (Opcional) además medir recall en las fotos propias etiquetadas en Roboflow
    python src/entrenar_detector.py --fotos-yaml data/fotos_propias/data.yaml --fotos-split test

Salidas:
    models/detector_papa.pt            pesos best.pt copiados (no se suben al repo)
    runs/detector/<name>/              curvas, results.csv, matrices (Ultralytics)
    logs/detector_metricas.json        métricas val / test / fotos propias
    MLflow -> experimento HotPotato_Potato_Detection
"""
import argparse
import json
import re
import shutil
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="Entrena YOLO11n (1 clase: papa) y registra en MLflow.")
    p.add_argument("--data", default=str(PROJECT_ROOT / "data" / "detector" / "data.yaml"),
                   help="data.yaml del dataset YOLO (por defecto, composiciones multi-papa)")
    p.add_argument("--model", default="yolo11n.pt", help="Pesos de partida (preentrenados en COCO)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch", type=int, default=16, help="Bajar a 8 si la GPU se queda sin VRAM")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="'0' para GPU, 'cpu' para CPU; vacío = automático")
    p.add_argument("--name", default="yolo11n_papa", help="Nombre de la corrida")
    p.add_argument("--experiment", default="HotPotato_Potato_Detection", help="Experimento MLflow")
    p.add_argument("--fotos-yaml", default=None, help="data.yaml de las fotos propias (opcional)")
    p.add_argument("--fotos-split", default="test", help="Split de las fotos propias a evaluar")
    p.add_argument("--no-copy", action="store_true", help="No copiar best.pt a models/detector_papa.pt")
    return p.parse_args()


def limpiar_nombre(col: str) -> str:
    """MLflow solo acepta letras, números, _ - . / y espacios en los nombres de métricas."""
    return re.sub(r"[^\w\-./ ]", "", col.strip())


def evaluar(model, data_yaml: str, split: str, args, nombre: str) -> dict:
    m = model.val(
        data=data_yaml, split=split, imgsz=args.imgsz, batch=args.batch, device=args.device,
        project=str(PROJECT_ROOT / "runs" / "detector"), name=nombre, exist_ok=True,
        plots=True, verbose=False,
    )
    return {
        "mAP50": round(float(m.box.map50), 4),
        "mAP50-95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "carpeta": str(PROJECT_ROOT / "runs" / "detector" / nombre),
    }


def main():
    args = parse_args()

    import mlflow
    import pandas as pd
    from ultralytics import YOLO, settings

    # La integración automática de Ultralytics con MLflow se desactiva para registrar
    # nosotros mismos, con el nombre de experimento que usa el informe (sección 8.2).
    settings.update({"mlflow": False})

    data_yaml = Path(args.data).resolve()
    if not data_yaml.exists():
        raise SystemExit(f"No existe {data_yaml}. Genera primero el dataset "
                         f"(src/datos/cajas_otsu.py o src/datos/componer_multipapa.py).")

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.name) as run:
        mlflow.log_params({
            "modelo_base": args.model, "data": str(data_yaml), "imgsz": args.imgsz,
            "epochs": args.epochs, "patience": args.patience, "batch": args.batch,
            "seed": args.seed, "clases": "papa", "device": args.device or "auto",
        })

        # ---- 1. Entrenamiento --------------------------------------------------
        model = YOLO(args.model)
        t0 = time.time()
        model.train(
            data=str(data_yaml), imgsz=args.imgsz, epochs=args.epochs, patience=args.patience,
            batch=args.batch, seed=args.seed, deterministic=True, device=args.device,
            project=str(PROJECT_ROOT / "runs" / "detector"), name=args.name, exist_ok=True,
            plots=True, verbose=True,
        )
        minutos = (time.time() - t0) / 60.0
        run_dir = Path(model.trainer.save_dir)
        best = run_dir / "weights" / "best.pt"
        if not best.exists():
            raise SystemExit(f"No se encontró {best}; revisa la salida del entrenamiento.")

        # Métricas época por época (results.csv de Ultralytics)
        csv_path = run_dir / "results.csv"
        epocas = 0
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df.columns = [c.strip() for c in df.columns]
            epocas = len(df)
            for _, fila in df.iterrows():
                paso = int(fila["epoch"])
                for col in df.columns:
                    if col != "epoch":
                        mlflow.log_metric(limpiar_nombre(col), float(fila[col]), step=paso)

        # ---- 2. Evaluación del mejor modelo ------------------------------------
        best_model = YOLO(str(best))
        resultados = {
            "val": evaluar(best_model, str(data_yaml), "val", args, f"{args.name}_val"),
            "test": evaluar(best_model, str(data_yaml), "test", args, f"{args.name}_test"),
        }
        if args.fotos_yaml:
            fotos_yaml = str(Path(args.fotos_yaml).resolve())
            resultados["fotos_propias"] = evaluar(best_model, fotos_yaml, args.fotos_split, args,
                                                  f"{args.name}_fotos_propias")

        for grupo, mets in resultados.items():
            for k, v in mets.items():
                if k != "carpeta":
                    mlflow.log_metric(limpiar_nombre(f"{grupo}_{k}").replace("-", "_"), v)
        mlflow.log_metric("minutos_entrenamiento", round(minutos, 2))
        mlflow.log_metric("epocas_ejecutadas", epocas)

        # ---- 3. Artefactos -----------------------------------------------------
        for f in run_dir.glob("*.png"):
            mlflow.log_artifact(str(f), "graficos_entrenamiento")
        if csv_path.exists():
            mlflow.log_artifact(str(csv_path), "graficos_entrenamiento")
        for grupo, mets in resultados.items():
            for f in Path(mets["carpeta"]).glob("*.png"):
                mlflow.log_artifact(str(f), f"graficos_{grupo}")
        mlflow.log_artifact(str(best), "weights")

        if not args.no_copy:
            destino = PROJECT_ROOT / "models" / "detector_papa.pt"
            destino.parent.mkdir(exist_ok=True)
            shutil.copy2(best, destino)

        salida = {
            "run_id": run.info.run_id,
            "experimento": args.experiment,
            "data": str(data_yaml),
            "minutos_entrenamiento": round(minutos, 2),
            "epocas_ejecutadas": epocas,
            "hiperparametros": {"imgsz": args.imgsz, "epochs": args.epochs, "patience": args.patience,
                                "batch": args.batch, "seed": args.seed},
            "metricas": {g: {k: v for k, v in m.items() if k != "carpeta"} for g, m in resultados.items()},
            "pesos": str(best),
        }
        logs_dir = PROJECT_ROOT / "logs"
        logs_dir.mkdir(exist_ok=True)
        (logs_dir / "detector_metricas.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")

    # ---- Resumen -----------------------------------------------------------------
    print("\n================ RESUMEN DEL DETECTOR ================")
    print(f"Tiempo de entrenamiento: {minutos:.1f} min ({epocas} épocas)")
    for grupo, mets in resultados.items():
        print(f"{grupo:>14}: mAP50={mets['mAP50']:.4f}  mAP50-95={mets['mAP50-95']:.4f}  "
              f"P={mets['precision']:.4f}  R={mets['recall']:.4f}")
    map50_test = resultados["test"]["mAP50"]
    print("\nSiguiente paso (registro en el Model Registry, criterio mAP50 >= 0.90):")
    print(f"  python src/registrar_detector_mlflow.py --weights models/detector_papa.pt "
          f"--map50 {map50_test:.4f} --experiment {args.experiment}")


if __name__ == "__main__":
    main()
