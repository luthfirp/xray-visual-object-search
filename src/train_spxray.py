from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = ROOT / "SPXray.yaml"
MODEL_NAME = "yolo26n.pt"

EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 12
WORKERS = 2
SEED = 42
PATIENCE = 15

PROJECT = ROOT / "runs" / "detect"
EXPERIMENT_NAME = "spxray_yolo26n_50ep"

def main():
    model = YOLO(MODEL_NAME)
    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        device=0,
        amp=True,
        patience=PATIENCE,
        seed=SEED,
        plots=True,
        save=True,
        cache=False,
        project=str(PROJECT),
        name=EXPERIMENT_NAME,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Best model: {PROJECT / EXPERIMENT_NAME / 'weights' / 'best.pt'}")
    print(f"Last model: {PROJECT / EXPERIMENT_NAME / 'weights' / 'last.pt'}")
    print(f"Results: {PROJECT / EXPERIMENT_NAME}")

if __name__ == "__main__":
    main()