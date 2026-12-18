
from pathlib import Path
from collections import Counter
import yaml

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
YAML_PATH = ROOT / "SPXray.yaml"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ==========================================
# LOAD YAML
# ==========================================

with open(YAML_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

dataset_path = ROOT / config["path"]
class_names = config["names"]
num_classes = config["nc"]

print("=" * 65)
print("SPXRAY DATASET INSPECTION")
print("=" * 65)

print(f"Dataset path : {dataset_path}")
print(f"Number class : {num_classes}")

print("\nClass mapping:")
for class_id, class_name in enumerate(class_names):
    print(f"  {class_id}: {class_name}")


# ==========================================
# INSPECT EACH SPLIT
# ==========================================

for split in ["train", "val", "test"]:

    image_dir = dataset_path / "images" / split
    label_dir = dataset_path / "labels" / split

    print("\n" + "=" * 65)
    print(f"SPLIT: {split.upper()}")
    print("=" * 65)

    if not image_dir.exists() or not label_dir.exists():
        print("ERROR: Image or label directory not found!")
        print(f"Image directory: {image_dir}")
        print(f"Label directory: {label_dir}")
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    class_counts = Counter()
    objects_per_image = []
    empty_labels = 0
    invalid_rows = []
    invalid_class_ids = []

    for label_file in labels:

        lines = label_file.read_text(
            encoding="utf-8"
        ).strip().splitlines()

        if not lines or lines == [""]:
            empty_labels += 1
            objects_per_image.append(0)
            continue

        valid_object_count = 0

        for line_number, line in enumerate(lines, start=1):

            parts = line.split()

            if len(parts) != 5:
                invalid_rows.append(
                    (label_file.name, line_number, "Wrong column count")
                )
                continue

            try:
                class_id = int(float(parts[0]))
                x_center, y_center, width, height = map(
                    float, parts[1:]
                )
            except ValueError:
                invalid_rows.append(
                    (label_file.name, line_number, "Non-numeric value")
                )
                continue

            if not 0 <= class_id < num_classes:
                invalid_class_ids.append(
                    (label_file.name, line_number, class_id)
                )
                continue

            if (
                not all(
                    0 <= value <= 1
                    for value in [x_center, y_center, width, height]
                )
                or width <= 0
                or height <= 0
                or x_center - width / 2 < -1e-6
                or y_center - height / 2 < -1e-6
                or x_center + width / 2 > 1 + 1e-6
                or y_center + height / 2 > 1 + 1e-6
            ):
                invalid_rows.append(
                    (label_file.name, line_number, "Invalid bbox")
                )
                continue

            class_counts[class_id] += 1
            valid_object_count += 1

        objects_per_image.append(valid_object_count)

    # ======================================
    # SUMMARY
    # ======================================

    print(f"Images              : {len(images):,}")
    print(f"Label files         : {len(labels):,}")
    print(f"Images without label: {len(missing_labels):,}")
    print(f"Orphan labels       : {len(orphan_labels):,}")
    print(f"Empty label files   : {empty_labels:,}")

    print("\nObject statistics:")
    total_objects = sum(class_counts.values())

    print(f"Total objects       : {total_objects:,}")

    if objects_per_image:
        print(
            f"Average objects/image: "
            f"{sum(objects_per_image) / len(objects_per_image):.2f}"
        )

        print(
            f"Images with multiple objects: "
            f"{sum(n > 1 for n in objects_per_image):,}"
        )

    print("\nClass distribution:")

    for class_id, class_name in enumerate(class_names):
        count = class_counts[class_id]
        percentage = (
            count / total_objects * 100
            if total_objects > 0 else 0
        )

        print(
            f"{class_id:2d}. {class_name:12s}: "
            f"{count:8,} ({percentage:5.2f}%)"
        )

    # ======================================
    # ANNOTATION VALIDATION
    # ======================================

    print("\nAnnotation validation:")
    print(f"Invalid annotation rows: {len(invalid_rows):,}")
    print(f"Invalid class IDs      : {len(invalid_class_ids):,}")

    if missing_labels:
        print("Example missing labels:", list(missing_labels)[:5])

    if orphan_labels:
        print("Example orphan labels:", list(orphan_labels)[:5])

    if invalid_rows:
        print("Example invalid rows:", invalid_rows[:5])

    if invalid_class_ids:
        print("Example invalid class IDs:", invalid_class_ids[:5])

print("\n" + "=" * 65)
print("INSPECTION FINISHED")
print("=" * 65)
