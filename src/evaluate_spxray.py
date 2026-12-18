
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = ROOT / "SPXray.yaml"
MODEL_PATH = (
    ROOT
    / "runs"
    / "detect"
    / "spxray_yolo26n_50ep"
    / "weights"
    / "best.pt"
)

IMAGE_SIZE = 640
BATCH_SIZE = 12

PROJECT = ROOT / "runs" / "detect"

def main():
    model = YOLO(str(MODEL_PATH))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        conf=0.3,
        device=0,
        plots=True,
        project=str(PROJECT),
        name="spxray_test_evaluation",
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)

    print(f"Precision   : {metrics.box.mp:.4f}")
    print(f"Recall      : {metrics.box.mr:.4f}")
    print(f"mAP50       : {metrics.box.map50:.4f}")
    print(f"mAP50-95    : {metrics.box.map:.4f}")

    print("\nPer-class results:")

    for class_id, class_name in model.names.items():

        precision, recall, ap50, ap = (
            metrics.box.class_result(class_id)
        )

        print(
            f"{class_id:2d}. {class_name:12s} | "
            f"P: {precision:.4f} | "
            f"R: {recall:.4f} | "
            f"mAP50: {ap50:.4f} | "
            f"mAP50-95: {ap:.4f}"
        )

    print("\nEvaluation completed!")

if __name__ == "__main__":
    main()