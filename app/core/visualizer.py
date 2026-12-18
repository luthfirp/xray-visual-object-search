import cv2
import numpy as np

from PIL import Image


# ==========================================
# CLASS COLORS (RGB)
# ==========================================

CLASS_COLORS = [
    (56, 189, 248),
    (34, 197, 94),
    (249, 115, 22),
    (168, 85, 247),
    (236, 72, 153),
    (234, 179, 8),
    (239, 68, 68),
    (99, 102, 241),
    (20, 184, 166),
    (132, 204, 22),
    (251, 146, 60),
    (244, 114, 182)
]


# ==========================================
# DRAW DETECTIONS
# ==========================================

def draw_detections(image, detections):

    canvas = np.array(image).copy()

    for detection in detections:

        class_id = detection["class_id"]

        color = CLASS_COLORS[
            class_id % len(CLASS_COLORS)
        ]

        x1, y1, x2, y2 = map(
            int, detection["bbox"]
        )

        confidence = detection["confidence"]

        label = (
            f"{detection['object_id']} "
            f"{confidence:.1%}"
        )

        # Bounding box
        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Label dimensions
        (text_width, text_height), _ = (
            cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                1
            )
        )

        label_y = max(y1, text_height + 10)

        # Label background
        cv2.rectangle(
            canvas,
            (x1, label_y - text_height - 10),
            (x1 + text_width + 10, label_y),
            color,
            -1
        )

        # Label text
        cv2.putText(
            canvas,
            label,
            (x1 + 5, label_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return Image.fromarray(canvas)

# ==========================================
# HIGHLIGHT SELECTED OBJECTS
# ==========================================

def highlight_objects(
    image,
    selected_detections,
    dim_factor=0.25
):

    original = np.array(image).copy()

    # Return original image if no object is selected
    if not selected_detections:
        return image.copy()

    height, width = original.shape[:2]

    # Dim the entire image
    canvas = (
        original.astype(np.float32) * dim_factor
    ).astype(np.uint8)

    # Restore selected object regions
    for detection in selected_detections:

        x1, y1, x2, y2 = map(
            int, detection["bbox"]
        )

        # Keep coordinates inside image boundaries
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))

        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            continue

        canvas[y1:y2, x1:x2] = (
            original[y1:y2, x1:x2]
        )

    # Convert back to PIL image
    highlighted_image = Image.fromarray(canvas)

    # Draw bounding boxes only for selected objects
    return draw_detections(
        highlighted_image,
        selected_detections
    )