from collections import Counter


# ==========================================
# GET AVAILABLE CLASSES
# ==========================================

def get_available_classes(detections):

    return sorted({
        detection["class_name"]
        for detection in detections
    })


# ==========================================
# SEARCH BY CLASS
# ==========================================

def search_by_class(detections, class_name):

    return [
        detection
        for detection in detections
        if detection["class_name"] == class_name
    ]


# ==========================================
# SEARCH BY INSTANCE
# ==========================================

def search_by_instance(detections, object_id):

    return next(
        (
            detection
            for detection in detections
            if detection["object_id"] == object_id
        ),
        None
    )


# ==========================================
# CLASS DISTRIBUTION
# ==========================================

def get_class_distribution(detections):

    return dict(
        Counter(
            detection["class_name"]
            for detection in detections
        )
    )

# ==========================================
# SEARCH BY COORDINATES
# ==========================================

def search_by_coordinates(detections, x, y):

    matched_objects = []

    for detection in detections:

        x1, y1, x2, y2 = detection["bbox"]

        if x1 <= x <= x2 and y1 <= y <= y2:

            matched_objects.append(detection)

    if not matched_objects:
        return None

    # Prioritize the smallest bounding box
    # when multiple bounding boxes overlap
    return min(
        matched_objects,
        key=lambda obj: (
            obj["area"],
            -obj["confidence"]
        )
    )