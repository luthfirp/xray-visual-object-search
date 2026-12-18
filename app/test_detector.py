import streamlit as st

from core.detector import (
    load_model,
    detect_objects,
    get_device_name
)

from core.visualizer import draw_detections
from utils.image_utils import load_image


st.set_page_config(
    page_title="Model Integration Test",
    layout="wide"
)

st.title("Model Integration Test")

try:

    model = load_model()

    st.success("Model loaded successfully")

    st.write("Processing device:", get_device_name())

    st.write("Model classes:", model.names)

except Exception as error:

    st.error(f"Failed to load model: {error}")

    st.stop()


uploaded_file = st.file_uploader(
    "Upload X-Ray Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = load_image(uploaded_file)

    if st.button("Run Detection", type="primary"):

        with st.spinner("Running object detection..."):

            detections, metrics = detect_objects(image)

            annotated_image = draw_detections(
                image,
                detections
            )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Original Image")
            st.image(image)

        with col2:

            st.subheader("Detection Result")
            st.image(annotated_image)

        st.subheader("Detection Results")

        st.dataframe(detections)

        st.subheader("Processing Metrics")

        st.json(metrics)