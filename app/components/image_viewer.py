from streamlit_image_coordinates import (
    streamlit_image_coordinates
)


# ==========================================
# INTERACTIVE IMAGE VIEWER
# ==========================================

def interactive_image_viewer(image, key):

    click_data = streamlit_image_coordinates(
        image,
        use_column_width=True,
        key=key
    )

    return click_data


# ==========================================
# CONVERT DISPLAY COORDINATES
# ==========================================

def convert_click_coordinates(
    click_data,
    original_width,
    original_height
):

    if click_data is None:
        return None

    display_width = click_data.get(
        "width",
        original_width
    )

    display_height = click_data.get(
        "height",
        original_height
    )

    if display_width <= 0 or display_height <= 0:
        return None

    scale_x = original_width / display_width

    scale_y = original_height / display_height

    original_x = click_data["x"] * scale_x

    original_y = click_data["y"] * scale_y

    return original_x, original_y