
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt
import yaml

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
YAML_PATH = ROOT / "SPXray.yaml"

NUM_SAMPLES = 4
SEED = 42

random.seed(SEED)

with open(YAML_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

DATASET_PATH = ROOT / config["path"]
CLASS_NAMES = config["names"]

# Colors in BGR
BOX_COLOR = (0, 255, 0)

# ==========================================
# FUNCTION: LOAD ANNOTATION
# ==========================================

def load_annotations(label_path):
    annotations = []

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])
            x_center, y_center, width, height = map(float, values[1:])

            annotations.append(
                (class_id, x_center, y_center, width, height)
            )

    return annotations


# ==========================================
# FUNCTION: DRAW BOUNDING BOX
# ==========================================

def draw_boxes(image, annotations):
    h, w = image.shape[:2]

    for class_id, xc, yc, bw, bh in annotations:

        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        class_name = CLASS_NAMES[class_id]

        cv2.rectangle(
            image, (x1, y1), (x2, y2), BOX_COLOR, 2
        )

        cv2.putText(
            image,
            class_name,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            BOX_COLOR,
            2
        )

    return image


# ==========================================
# SELECT SAMPLES
# ==========================================

for split in ["train", "val", "test"]:

    image_dir = DATASET_PATH / "images" / split
    label_dir = DATASET_PATH / "labels" / split

    image_files = list(image_dir.glob("*"))

    multi_object = []
    gun_samples = []
    knife_samples = []

    for image_path in image_files:

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        annotations = load_annotations(label_path)
        class_ids = [ann[0] for ann in annotations]

        if len(annotations) > 1:
            multi_object.append(image_path)

        if 6 in class_ids:
            gun_samples.append(image_path)

        if 10 in class_ids:
            knife_samples.append(image_path)

    selected = []

    # Select multiple-object samples
    selected += random.sample(
        multi_object,
        min(NUM_SAMPLES, len(multi_object))
    )

    # Select Gun samples
    selected += random.sample(
        gun_samples,
        min(NUM_SAMPLES, len(gun_samples))
    )

    # Select Knife samples
    selected += random.sample(
        knife_samples,
        min(NUM_SAMPLES, len(knife_samples))
    )

    # Remove duplicate image paths
    selected = list(dict.fromkeys(selected))

    print(f"\nVisualizing {split}: {len(selected)} images")

    fig, axes = plt.subplots(
        3, NUM_SAMPLES,
        figsize=(18, 12)
    )

    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for idx, image_path in enumerate(selected):

        label_path = label_dir / f"{image_path.stem}.txt"

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        annotations = load_annotations(label_path)
        image = draw_boxes(image, annotations)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        axes[idx].imshow(image)
        axes[idx].set_title(
            f"{image_path.name}\n"
            f"Objects: {len(annotations)}",
            fontsize=9
        )
        axes[idx].axis("off")

    plt.suptitle(
        f"SPXray - {split.upper()} Samples",
        fontsize=16
    )

    plt.tight_layout()

    output_dir = ROOT / "runs" / "spxray_visualization"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_dir / f"{split}_samples.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

print("\nVisualization completed!")
