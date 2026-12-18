import hashlib

from time import perf_counter

import streamlit as st

from core.detector import detect_objects

from core.visualizer import (
    draw_detections,
    highlight_objects
)

from core.object_search import (
    search_by_coordinates,
    search_by_instance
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
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Clickable Bounding Box Test",
    layout="wide"
)


# ==========================================
# SESSION STATE
# ==========================================

DEFAULT_STATE = {
    "image_hash": None,
    "original_image": None,
    "detections": None,
    "processing_metrics": None,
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

    st.session_state.inference_count = 0


# ==========================================
# PAGE HEADER
# ==========================================

st.title("Clickable Bounding Box Test")

st.caption(
    "Select detected objects directly "
    "from the X-ray image."
)


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload X-Ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    image_hash = hashlib.sha256(
        image_bytes
    ).hexdigest()

    if image_hash != st.session_state.image_hash:

        reset_detection()

        st.session_state.original_image = None
        st.session_state.image_hash = None

        try:

            st.session_state.original_image = (
                load_image(uploaded_file)
            )

            st.session_state.image_hash = image_hash

        except Exception as error:

            st.error(
                f"Failed to load image: {error}"
            )

            st.stop()

else:

    if st.session_state.image_hash is not None:

        reset_detection()

        st.session_state.original_image = None
        st.session_state.image_hash = None

    st.info("Upload an X-ray image to begin.")

    st.stop()


# ==========================================
# DETECTION BUTTON
# ==========================================

image = st.session_state.original_image

if st.button(
    "Detect Objects",
    type="primary",
    key="run_detection"
):

    reset_detection()

    try:

        with st.spinner("Running object detection..."):

            detections, metrics = detect_objects(
                image
            )

        st.session_state.detections = detections

        st.session_state.processing_metrics = (
            metrics
        )

        st.session_state.inference_count += 1

    except Exception as error:

        st.error(
            f"Detection failed: {error}"
        )


# ==========================================
# GET DETECTION RESULTS
# ==========================================

detections = st.session_state.detections

metrics = st.session_state.processing_metrics

if detections is None:

    st.image(image)

    st.stop()


# ==========================================
# DETECTION SUMMARY
# ==========================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Detected Objects",
    len(detections)
)

col2.metric(
    "Inference Time",
    f"{metrics['inference']:.2f} ms"
)

col3.metric(
    "Inference Count",
    st.session_state.inference_count
)

if not detections:

    st.warning(
        "No objects detected in this image."
    )

    st.image(image)

    st.stop()


# ==========================================
# MAIN WORKSPACE
# ==========================================

viewer_col, details_col = st.columns([2, 1])


# ==========================================
# INTERACTIVE X-RAY VIEWER
# ==========================================

with viewer_col:

    st.subheader("Interactive X-Ray Viewer")

    st.button(
        "Reset Selection",
        key="reset_bbox_selection",
        on_click=reset_selection
    )

    selected_object = search_by_instance(
        detections,
        st.session_state.selected_object_id
    )

    # Display all detections or selected object
    if selected_object is not None:

        displayed_image = highlight_objects(
            image,
            [selected_object]
        )

        st.caption(
            f"Selected: "
            f"{selected_object['object_id']}"
        )

    else:

        displayed_image = draw_detections(
            image,
            detections
        )

        st.caption(
            "Click inside a bounding box "
            "to inspect an object."
        )

    # Capture click coordinates
    click_data = interactive_image_viewer(
        displayed_image,
        key=(
            f"bbox_viewer_"
            f"{st.session_state.viewer_version}"
        )
    )

    # Process only new click events
    # ==========================================
# PROCESS CLICK EVENT
# ==========================================

if (
    click_data is not None
    and click_data != st.session_state.last_click
):

    st.session_state.last_click = click_data.copy()

    coordinates = convert_click_coordinates(
        click_data,
        image.width,
        image.height
    )

    if coordinates is not None:

        x, y = coordinates

        st.session_state.click_coordinates = (x, y)

        start_time = perf_counter()

        # ==================================
        # CASE 1: NO OBJECT SELECTED
        # ==================================

        if selected_object is None:

            matched_object = search_by_coordinates(
                detections,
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

                # Reinitialize viewer to prevent
                # previous click events from persisting
                st.session_state.viewer_version += 1
                st.session_state.last_click = None

                st.rerun()

        # ==================================
        # CASE 2: OBJECT ALREADY SELECTED
        # ==================================

        else:

            x1, y1, x2, y2 = selected_object["bbox"]

            clicked_inside = (
                x1 <= x <= x2
                and y1 <= y <= y2
            )

            if not clicked_inside:

                reset_selection()

                st.rerun()

# ==========================================
# SELECTED OBJECT DETAILS
# ==========================================

selected_object = search_by_instance(
    detections,
    st.session_state.selected_object_id
)

with details_col:

    st.subheader("Selected Object Details")

    if selected_object is None:

        st.info(
            "Click a bounding box to display "
            "object information."
        )

    else:

        cropped_image = crop_object(
            image,
            selected_object["bbox"]
        )

        st.image(
            cropped_image,
            caption=selected_object["object_id"],
            use_container_width=True
        )

        st.metric(
            "Object ID",
            selected_object["object_id"]
        )

        st.metric(
            "Class",
            selected_object["class_name"]
        )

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

        st.metric(
            "Area Ratio",
            f"{selected_object['area_ratio']:.2f}%"
        )

        if st.session_state.search_time is not None:

            st.metric(
                "Search Time",
                f"{st.session_state.search_time:.4f} ms"
            )

        st.markdown(
            "**Bounding Box Coordinates**"
        )

        st.write(
            selected_object["bbox"]
        )


# ==========================================
# DEBUG INFORMATION
# ==========================================

with st.expander("Debug Information"):

    st.write(
        "Original Image Size:",
        image.size
    )

    st.write(
        "Raw Click Data:",
        st.session_state.last_click
    )

    st.write(
        "Converted Coordinates:",
        st.session_state.click_coordinates
    )

    st.write(
        "Selected Object ID:",
        st.session_state.selected_object_id
    )

    st.write(
        "Inference Count:",
        st.session_state.inference_count
    )

    st.write(
        "All Detections:"
    )

    st.dataframe(detections)