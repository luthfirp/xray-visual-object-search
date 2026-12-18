from collections import Counter
from time import perf_counter

import streamlit as st
import torch
from ultralytics import YOLO

from config import (
    MODEL_PATH,
    CONF_THRESHOLD,
    IOU_THRESHOLD,
    IMAGE_SIZE
)


# ==========================================
# DEVICE CONFIGURATION
# ==========================================

def get_device():
    return 0 if torch.cuda.is_available() else "cpu"


def get_device_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)

    return "CPU"


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))

    return model


# ==========================================
# OBJECT DETECTION
# ==========================================

def detect_objects(image):

    model = load_model()
    device = get_device()

    start_time = perf_counter()

    results = model.predict(
        source=image,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMAGE_SIZE,
        device=device,
        verbose=False
    )

    total_time = (
        perf_counter() - start_time
    ) * 1000

    result = results[0]

    detections = []
    class_counter = Counter()

    image_width, image_height = image.size
    image_area = image_width * image_height

    # ======================================
    # EXTRACT DETECTION RESULTS
    # ======================================

    if result.boxes is not None:

        for index, box in enumerate(result.boxes):

            class_id = int(box.cls.item())
            class_name = model.names[class_id]

            confidence = float(box.conf.item())

            x1, y1, x2, y2 = (
                box.xyxy[0].tolist()
            )

            width = x2 - x1
            height = y2 - y1

            bbox_area = width * height

            area_ratio = (
                bbox_area / image_area
            ) * 100

            class_counter[class_name] += 1

            object_id = (
                f"{class_name} "
                f"#{class_counter[class_name]}"
            )

            detections.append({
                "id": index,
                "object_id": object_id,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "width": width,
                "height": height,
                "area": bbox_area,
                "area_ratio": area_ratio
            })

    # ======================================
    # PROCESSING METRICS
    # ======================================

    processing_metrics = {
        "preprocessing": result.speed.get(
            "preprocess", 0
        ),
        "inference": result.speed.get(
            "inference", 0
        ),
        "postprocessing": result.speed.get(
            "postprocess", 0
        ),
        "total_time": total_time,
        "device": get_device_name()
    }

    return detections, processing_metrics