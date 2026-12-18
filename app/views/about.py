import streamlit as st

from config import (
    APP_NAME,
    MODEL_NAME,
    DATASET_NAME,
    CLASS_NAMES,
    CONF_THRESHOLD
)


# ==========================================
# PAGE HEADER
# ==========================================

st.title("About")

st.caption(
    "Project information and system overview."
)


# ==========================================
# PROJECT OVERVIEW
# ==========================================

st.subheader("Project Overview")

st.markdown(
    f"""
    **{APP_NAME}** is a computer vision application
    designed to support interactive visual object
    search on X-ray baggage images.

    The system utilizes an object detection model
    to identify and localize objects within an image.

    Users can directly interact with detected
    bounding boxes to select, highlight, and inspect
    individual objects without performing repeated
    model inference.
    """
)


# ==========================================
# OBJECTIVES
# ==========================================

st.subheader("Project Objectives")

st.markdown(
    """
    - Detect objects within X-ray baggage images.
    - Locate detected objects using bounding boxes.
    - Enable interactive object selection through
      spatial coordinates.
    - Highlight and isolate selected object regions.
    - Display cropped images and detailed object
      information.
    - Provide detection and processing information.
    - Enable interactive object inspection without
      repeated model inference.
    """
)


# ==========================================
# SUPPORTED OBJECT CLASSES
# ==========================================

st.subheader("Supported Object Classes")

columns = st.columns(3)

for index, class_name in enumerate(CLASS_NAMES):

    with columns[index % 3]:

        with st.container(border=True):

            st.markdown(f"**{class_name}**")


# ==========================================
# TECHNOLOGY STACK
# ==========================================

st.subheader("Technology Stack")

with st.container(border=True):

    st.markdown(
        f"""
        | Component | Technology |
        |---|---|
        | Object Detection | {MODEL_NAME} |
        | Dataset | {DATASET_NAME} |
        | Application Framework | Streamlit |
        | Deep Learning | PyTorch |
        | Detection Framework | Ultralytics |
        | Image Processing | OpenCV, Pillow |
        | Visualization | Plotly |
        | Confidence Threshold | {CONF_THRESHOLD:.2f} |
        """
    )

# ==========================================
# DEVELOPMENT TEAM
# ==========================================

st.subheader("Development Team")

with st.container(border=True):

    st.markdown("**Computer Vision – Final Project**")

    st.caption("Visual Object Search on X-Ray Baggage Images")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Group**")
        st.write("Reminisensi")

    with col2:
        st.markdown("**Class**")
        st.write("IF-47-GAB02")

    st.table([
        {
            "Name": "Luthfi Revansyah Pratama",
            "NIM": "103012580027"
        },
    ])

# ==========================================
# SYSTEM LIMITATIONS
# ==========================================

st.subheader("System Limitations")

st.warning(
    """
    The system may produce false positive and false
    negative detections, particularly in complex
    X-ray images.

    The application is intended as an academic
    computer vision prototype and should not be
    used as a replacement for professional
    security inspection.
    """
)