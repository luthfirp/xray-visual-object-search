import hashlib
from time import perf_counter

import streamlit as st

from config import (
    CONF_THRESHOLD,
    NUM_CLASSES
)

from core.detector import detect_objects

from core.visualizer import (
    draw_detections,
    highlight_objects
)

from core.object_search import (
    search_by_coordinates,
    search_by_instance,
    get_class_distribution
)

from components.image_viewer import (
    interactive_image_viewer,
    convert_click_coordinates
)

from utils.image_utils import (
    load_image,
    crop_object
)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

DEFAULT_STATE = {
    "image_hash": None,
    "original_image": None,
    "detections": None,
    "processing_metrics": None,
    "view_mode": "Original",
    "selected_object_id": None,
    "last_click": None,
    "search_time": None,
    "click_coordinates": None,
    "viewer_version": 0,
    "inference_count": 0
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def reset_selection():

    st.session_state.selected_object_id = None
    st.session_state.last_click = None
    st.session_state.search_time = None
    st.session_state.click_coordinates = None

    st.session_state.viewer_version += 1


def reset_detection():

    reset_selection()

    st.session_state.detections = None
    st.session_state.processing_metrics = None

    st.session_state.view_mode = "Original"


def reset_image():

    reset_detection()

    st.session_state.image_hash = None
    st.session_state.original_image = None
    st.session_state.inference_count = 0


def change_view_mode():

    reset_selection()


# ==========================================
# PAGE HEADER
# ==========================================

st.title("Visual Object Search")

st.caption(
    "Inspect, detect, and interactively locate "
    "objects within X-ray baggage images."
)


# ==========================================
# DETECTION SUMMARY PLACEHOLDERS
# ==========================================

col1, col2, col3, col4 = st.columns(4)

total_placeholder = col1.empty()
classes_placeholder = col2.empty()
confidence_placeholder = col3.empty()
inference_placeholder = col4.empty()

st.divider()


# ==========================================
# MAIN WORKSPACE
# ==========================================

viewer_col, control_col = st.columns([3, 1.4])


# ==========================================
# UPLOAD AND DETECTION PANEL
# ==========================================

with control_col:

    with st.container(border=True):

        st.subheader("Upload Image")

        uploaded_file = st.file_uploader(
            "Select an X-ray image",
            type=["jpg", "jpeg", "png"],
            key="xray_image_uploader"
        )

        # ==================================
        # HANDLE UPLOADED IMAGE
        # ==================================

        if uploaded_file is not None:

            image_bytes = uploaded_file.getvalue()

            image_hash = hashlib.sha256(
                image_bytes
            ).hexdigest()

            if image_hash != st.session_state.image_hash:

                reset_image()

                try:

                    st.session_state.original_image = (
                        load_image(uploaded_file)
                    )

                    st.session_state.image_hash = (
                        image_hash
                    )

                except Exception as error:

                    st.error(
                        f"Failed to load image: {error}"
                    )

        else:

            if st.session_state.image_hash is not None:

                reset_image()

        # ==================================
        # IMAGE INFORMATION
        # ==================================

        if st.session_state.original_image is not None:

            width, height = (
                st.session_state.original_image.size
            )

            st.caption(
                f"Resolution: {width} × {height} px"
            )

        # ==================================
        # DETECTION BUTTON
        # ==================================

        detect_button = st.button(
            "Detect Objects",
            type="primary",
            key="detect_objects_button",
            use_container_width=True,
            disabled=(
                st.session_state.original_image is None
            )
        )

        st.caption(
            f"Confidence threshold: {CONF_THRESHOLD:.2f}"
        )

        # ==================================
        # RUN OBJECT DETECTION
        # ==================================

        if detect_button:

            reset_detection()

            try:

                with st.spinner(
                    "Running object detection..."
                ):

                    detections, metrics = detect_objects(
                        st.session_state.original_image
                    )

                st.session_state.detections = (
                    detections
                )

                st.session_state.processing_metrics = (
                    metrics
                )

                st.session_state.view_mode = (
                    "All Detections"
                )

                st.session_state.inference_count += 1

                if detections:

                    st.success(
                        "Object detection completed."
                    )

                else:

                    st.warning(
                        "No objects detected."
                    )

            except Exception as error:

                st.error(
                    f"Detection failed: {error}"
                )


# ==========================================
# GET CURRENT SESSION DATA
# ==========================================

image = st.session_state.original_image

detections = st.session_state.detections

metrics = st.session_state.processing_metrics

has_results = detections is not None

available_detections = detections or []

selected_object = search_by_instance(
    available_detections,
    st.session_state.selected_object_id
)


# ==========================================
# DETECTION SUMMARY
# ==========================================

if has_results:

    total_objects = len(detections)

    unique_classes = len({
        detection["class_name"]
        for detection in detections
    })

    average_confidence = (
        sum(
            detection["confidence"]
            for detection in detections
        ) / total_objects
        if total_objects > 0
        else None
    )

    total_placeholder.metric(
        "Detected Objects",
        total_objects
    )

    classes_placeholder.metric(
        "Unique Classes",
        f"{unique_classes} / {NUM_CLASSES}"
    )

    confidence_placeholder.metric(
        "Average Confidence",
        f"{average_confidence:.2%}"
        if average_confidence is not None
        else "--"
    )

    inference_placeholder.metric(
        "Inference Time",
        f"{metrics['inference']:.2f} ms"
    )

else:

    total_placeholder.metric(
        "Detected Objects",
        "--"
    )

    classes_placeholder.metric(
        "Unique Classes",
        f"-- / {NUM_CLASSES}"
    )

    confidence_placeholder.metric(
        "Average Confidence",
        "--"
    )

    inference_placeholder.metric(
        "Inference Time",
        "--"
    )


# ==========================================
# INTERACTIVE X-RAY VIEWER
# ==========================================

with viewer_col:

    with st.container(border=True):

        st.subheader("X-Ray Viewer")

        # ==================================
        # VIEWER CONTROLS
        # ==================================

        mode_col, reset_col = st.columns([3, 1.5])

        with mode_col:

            st.radio(
                "Visualization Mode",
                options=[
                    "Original",
                    "All Detections"
                ],
                horizontal=True,
                key="view_mode",
                disabled=not has_results,
                on_change=change_view_mode
            )

        with reset_col:

            st.button(
                "Reset Selection",
                key="reset_bbox_selection",
                use_container_width=True,
                disabled=(
                    selected_object is None
                ),
                on_click=reset_selection
            )

        # ==================================
        # EMPTY IMAGE PLACEHOLDER
        # ==================================

        if image is None:

            st.markdown(
                """
                <div class="viewer-placeholder">
                    <h3>No X-Ray Image Loaded</h3>
                    <p>
                        Upload an X-ray baggage image
                        to start the inspection process.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # ==================================
        # ORIGINAL IMAGE MODE
        # ==================================

        elif (
            st.session_state.view_mode == "Original"
            or not has_results
        ):

            st.image(
                image,
                use_container_width=True
            )

            st.caption(
                "Original X-ray image."
            )

        # ==================================
        # EMPTY DETECTION RESULTS
        # ==================================

        elif not available_detections:

            st.image(
                image,
                use_container_width=True
            )

            st.warning(
                "No objects detected in this image."
            )

        # ==================================
        # INTERACTIVE DETECTION MODE
        # ==================================

        else:

            # Display selected object
            if selected_object is not None:

                displayed_image = highlight_objects(
                    image,
                    [selected_object]
                )

                st.caption(
                    f"Selected: "
                    f"{selected_object['object_id']}"
                )

            # Display all detections
            else:

                displayed_image = draw_detections(
                    image,
                    available_detections
                )

                st.caption(
                    "Click inside a bounding box "
                    "to inspect an object."
                )

            # ==============================
            # CAPTURE CLICK EVENT
            # ==============================

            click_data = interactive_image_viewer(
                displayed_image,
                key=(
                    f"bbox_viewer_"
                    f"{st.session_state.viewer_version}"
                )
            )

            # ==============================
            # PROCESS CLICK EVENT
            # ==============================

            if (
                click_data is not None
                and click_data != st.session_state.last_click
            ):

                st.session_state.last_click = (
                    click_data.copy()
                )

                coordinates = convert_click_coordinates(
                    click_data,
                    image.width,
                    image.height
                )

                if coordinates is not None:

                    x, y = coordinates

                    st.session_state.click_coordinates = (
                        x, y
                    )

                    start_time = perf_counter()

                    # ======================
                    # CASE 1:
                    # NO OBJECT SELECTED
                    # ======================

                    if selected_object is None:

                        matched_object = search_by_coordinates(
                            available_detections,
                            x,
                            y
                        )

                        if matched_object is not None:

                            st.session_state.selected_object_id = (
                                matched_object["object_id"]
                            )

                            st.session_state.search_time = (
                                perf_counter() - start_time
                            ) * 1000

                            # Reinitialize viewer
                            st.session_state.viewer_version += 1

                            st.session_state.last_click = None

                            st.rerun()

                    # ======================
                    # CASE 2:
                    # OBJECT ALREADY SELECTED
                    # ======================

                    else:

                        x1, y1, x2, y2 = (
                            selected_object["bbox"]
                        )

                        clicked_inside = (
                            x1 <= x <= x2
                            and y1 <= y <= y2
                        )

                        if not clicked_inside:

                            reset_selection()

                            st.rerun()

            # ==============================
            # USER INSTRUCTIONS
            # ==============================

            if selected_object is not None:

                st.info(
                    "Click outside the highlighted object "
                    "to return to all detections."
                )

            else:

                st.caption(
                    "Select any detected object "
                    "to view its detailed information."
                )


# ==========================================
# GET UPDATED SELECTED OBJECT
# ==========================================

selected_object = search_by_instance(
    available_detections,
    st.session_state.selected_object_id
)


# ==========================================
# DETECTED OBJECT LIST
# ==========================================

with control_col:

    with st.container(border=True):

        st.subheader("Detected Objects")

        if not has_results:

            st.info(
                "No detection results available."
            )

        elif not available_detections:

            st.warning(
                "No objects detected in this image."
            )

        else:

            for detection in available_detections:

                name = detection["object_id"]

                confidence = detection["confidence"]

                is_selected = (
                    selected_object is not None
                    and detection["object_id"]
                    == selected_object["object_id"]
                )

                if is_selected:

                    st.markdown(
                        f":green[**{name} — "
                        f"{confidence:.2%} (Selected)**]"
                    )

                else:

                    st.markdown(
                        f"**{name}** — {confidence:.2%}"
                    )

                st.progress(
                    float(confidence)
                )

            # ==============================
            # CLASS DISTRIBUTION
            # ==============================

            st.divider()

            st.markdown("**Class Distribution**")

            distribution = get_class_distribution(
                available_detections
            )

            for class_name, count in sorted(
                distribution.items()
            ):

                st.write(
                    f"{class_name}: {count}"
                )


# ==========================================
# SELECTED OBJECT DETAILS
# ==========================================

st.divider()

st.subheader("Selected Object Details")

crop_col, details_col = st.columns([1, 2])


# ==========================================
# OBJECT CROP
# ==========================================

with crop_col:

    with st.container(border=True):

        if selected_object is not None:

            cropped_image = crop_object(
                image,
                selected_object["bbox"]
            )

            st.image(
                cropped_image,
                caption=selected_object["object_id"],
                use_container_width=True
            )

        else:

            st.markdown(
                """
                <div class="crop-placeholder">
                    No Object Selected
                </div>
                """,
                unsafe_allow_html=True
            )


# ==========================================
# OBJECT INFORMATION
# ==========================================

with details_col:

    with st.container(border=True):

        col1, col2, col3 = st.columns(3)

        if selected_object is not None:

            # ==============================
            # OBJECT IDENTITY
            # ==============================

            with col1:

                st.metric(
                    "Object ID",
                    selected_object["object_id"]
                )

                st.metric(
                    "Class",
                    selected_object["class_name"]
                )

            # ==============================
            # CONFIDENCE AND DIMENSIONS
            # ==============================

            with col2:

                st.metric(
                    "Confidence",
                    f"{selected_object['confidence']:.2%}"
                )

                width = selected_object["width"]
                height = selected_object["height"]

                st.metric(
                    "Dimensions",
                    f"{width:.0f} × {height:.0f} px"
                )

            # ==============================
            # AREA RATIO AND SEARCH TIME
            # ==============================

            with col3:

                st.metric(
                    "Area Ratio",
                    f"{selected_object['area_ratio']:.2f}%"
                )

                search_time = (
                    st.session_state.search_time
                )

                st.metric(
                    "Search Time",
                    f"{search_time:.4f} ms"
                    if search_time is not None
                    else "--"
                )

            # ==============================
            # BOUNDING BOX COORDINATES
            # ==============================

            st.divider()

            st.markdown(
                "**Bounding Box Coordinates**"
            )

            x1, y1, x2, y2 = (
                selected_object["bbox"]
            )

            b1, b2, b3, b4 = st.columns(4)

            b1.metric("X Min", f"{x1:.0f}")
            b2.metric("Y Min", f"{y1:.0f}")
            b3.metric("X Max", f"{x2:.0f}")
            b4.metric("Y Max", f"{y2:.0f}")

        else:

            with col1:

                st.metric("Object ID", "--")
                st.metric("Class", "--")

            with col2:

                st.metric("Confidence", "--")
                st.metric("Dimensions", "--")

            with col3:

                st.metric("Area Ratio", "--")
                st.metric("Search Time", "--")


# ==========================================
# PROCESSING INFORMATION
# ==========================================

with st.expander("Processing Information"):

    if metrics is None:

        st.info(
            "Run object detection to display "
            "processing information."
        )

    else:

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Preprocessing",
                f"{metrics['preprocessing']:.2f} ms"
            )

        with col2:

            st.metric(
                "Inference",
                f"{metrics['inference']:.2f} ms"
            )

        with col3:

            st.metric(
                "Postprocessing",
                f"{metrics['postprocessing']:.2f} ms"
            )

        with col4:

            st.metric(
                "Prediction Time",
                f"{metrics['total_time']:.2f} ms"
            )

        st.caption(
            f"Processing device: {metrics['device']}"
        )

        st.caption(
            f"Inference count for current image: "
            f"{st.session_state.inference_count}"
        )