
from pathlib import Path
import random
import cv2
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "runs" / "detect" /
    "spxray_yolo26n_50ep" / "weights" / "best.pt"
)

IMAGE_DIR = ROOT / "dataset" / "SPXray" / "images" / "test"
LABEL_DIR = ROOT / "dataset" / "SPXray" / "labels" / "test"

OUTPUT_DIR = ROOT / "runs" / "visual_analysis" / "conf_030"

CONF = 0.30
IOU = 0.70
IMAGE_SIZE = 640

NUM_IMAGES = 15
SEED = 42

CLASS_NAMES = [
    "Baton", "Plier", "Hammer", "Powerbank",
    "Scissors", "Wrench", "Gun", "Bullet",
    "Sprayer", "Handcuffs", "Knife", "Lighter"
]

# Ground truth = hijau
GT_COLOR = (0, 255, 0)

# Prediction = biru
PRED_COLOR = (255, 0, 0)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def draw_box(image, box, color, label):
    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        image,
        label,
        (x1, max(y1 - 7, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )


def load_ground_truth(label_path, image_width, image_height):
    ground_truth = []

    if not label_path.exists():
        return ground_truth

    with open(label_path, "r") as file:
        for line in file:
            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id, cx, cy, w, h = map(float, values)

            x1 = (cx - w / 2) * image_width
            y1 = (cy - h / 2) * image_height
            x2 = (cx + w / 2) * image_width
            y2 = (cy + h / 2) * image_height

            ground_truth.append({
                "class_id": int(class_id),
                "box": [x1, y1, x2, y2]
            })

    return ground_truth


# ==========================================
# MAIN
# ==========================================

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Folder gambar tidak ditemukan: {IMAGE_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    # Ambil gambar test set yang memiliki lebih dari satu objek
    image_files = sorted(IMAGE_DIR.glob("*"))

    candidates = []

    for image_path in image_files:
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        with open(label_path, "r") as file:
            object_count = sum(
                1 for line in file if line.strip()
            )

        if object_count >= 2:
            candidates.append(image_path)

    if not candidates:
        raise RuntimeError(
            "Tidak ditemukan gambar multi-object."
        )

    random.seed(SEED)
    selected = random.sample(
        candidates,
        min(NUM_IMAGES, len(candidates))
    )

    print("=" * 60)
    print("SPXRAY VISUAL ANALYSIS - CONF 0.30")
    print("=" * 60)
    print(f"Total kandidat multi-object: {len(candidates)}")
    print(f"Gambar dipilih: {len(selected)}")

    for index, image_path in enumerate(selected, start=1):
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Gagal membaca: {image_path.name}")
            continue

        height, width = image.shape[:2]

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        # Load ground truth
        ground_truth = load_ground_truth(
            label_path, width, height
        )

        # Predict semua kelas
        results = model.predict(
            source=str(image_path),
            conf=CONF,
            iou=IOU,
            imgsz=IMAGE_SIZE,
            device=0,
            verbose=False
        )

        result = results[0]

        predictions = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())
                coordinates = box.xyxy[0].tolist()

                predictions.append({
                    "class_id": class_id,
                    "confidence": confidence,
                    "box": coordinates
                })

        # Draw GT
        for gt in ground_truth:
            class_name = CLASS_NAMES[gt["class_id"]]

            draw_box(
                image,
                gt["box"],
                GT_COLOR,
                f"GT: {class_name}"
            )

        # Draw predictions
        for pred in predictions:
            class_name = CLASS_NAMES[pred["class_id"]]

            draw_box(
                image,
                pred["box"],
                PRED_COLOR,
                f"Pred: {class_name} {pred['confidence']:.2f}"
            )

        output_path = (
            OUTPUT_DIR /
            f"{index:02d}_{image_path.name}"
        )

        cv2.imwrite(str(output_path), image)

        print(
            f"[{index:02d}] {image_path.name} | "
            f"GT: {len(ground_truth)} | "
            f"Pred: {len(predictions)}"
        )

    print("\nVisualisasi selesai.")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
