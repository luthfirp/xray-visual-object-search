from PIL import Image, ImageOps


# ==========================================
# LOAD UPLOADED IMAGE
# ==========================================

def load_image(uploaded_file):

    image = Image.open(uploaded_file)

    image = ImageOps.exif_transpose(image)

    image = image.convert("RGB")

    return image


# ==========================================
# CROP OBJECT
# ==========================================

def crop_object(image, bbox):

    x1, y1, x2, y2 = bbox

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))

    x2 = min(image.width, int(x2))
    y2 = min(image.height, int(y2))

    return image.crop(
        (x1, y1, x2, y2)
    )