
import cv2
import numpy as np

# Ukuran gambar yang akan diproses
IMAGE_SIZE = (224, 224)

def preprocess_image(image_rgb):
    # Mengubah ukuran gambar
    resized = cv2.resize(
        image_rgb,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
    )

    # Normalisasi nilai piksel
    normalized = resized.astype("float32") / 127.5 - 1.0

    return normalized


def make_preview(normalized_image):
    # Mengembalikan gambar agar bisa ditampilkan
    preview = (normalized_image + 1.0) * 127.5

    return np.clip(
        preview, 0, 255
    ).astype("uint8")
