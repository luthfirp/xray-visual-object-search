import streamlit as st

from config import (
    APP_NAME,
    ASSETS_DIR,
    MODEL_NAME,
    MODEL_PATH,
    DATASET_NAME,
    CONF_THRESHOLD,
    NUM_CLASSES
)

from core.detector import get_device_name


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# LOAD GLOBAL CSS
# ==========================================

def load_css():

    css_path = ASSETS_DIR / "style.css"

    if css_path.exists():

        with open(
            css_path,
            "r",
            encoding="utf-8"
        ) as file:

            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


load_css()


# ==========================================
# PAGE REGISTRATION
# ==========================================

visual_search_page = st.Page(
    "views/visual_search.py",
    title="Visual Object Search",
    icon=":material/search:",
    default=True
)

performance_page = st.Page(
    "views/model_performance.py",
    title="Model Performance",
    icon=":material/monitoring:"
)

about_page = st.Page(
    "views/about.py",
    title="About",
    icon=":material/info:"
)


# ==========================================
# NAVIGATION
# ==========================================

navigation = st.navigation(
    [
        visual_search_page,
        performance_page,
        about_page
    ],
    position="hidden"
)


# ==========================================
# CUSTOM SIDEBAR
# ==========================================

with st.sidebar:

    # Application branding
    st.title(APP_NAME)

    st.caption("X-Ray Baggage Inspection")

    st.divider()

    # Application navigation
    st.caption("Application")

    st.page_link(
        visual_search_page,
        label="Visual Object Search",
        icon=":material/search:"
    )

    st.caption("Details")

    st.page_link(
        performance_page,
        label="Model Performance",
        icon=":material/monitoring:"
    )

    st.page_link(
        about_page,
        label="About",
        icon=":material/info:"
    )

    st.divider()

    # Model configuration
    st.subheader("Model Configuration")

    st.markdown(
        f"""
        **Model:** {MODEL_NAME}

        **Dataset:** {DATASET_NAME}

        **Classes:** {NUM_CLASSES}

        **Confidence:** {CONF_THRESHOLD:.2f}
        """
    )

    st.divider()

    # Model availability
    if MODEL_PATH.exists():

        st.success("Model Available")

        st.caption(
            f"Device: {get_device_name()}"
        )

    else:

        st.error("Model weights not found")



# ==========================================
# RUN SELECTED PAGE
# ==========================================

navigation.run()