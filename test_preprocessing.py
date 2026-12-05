
import cv2
import numpy as np

from src.preprocessing import (
    preprocess_image,
    make_preview
)

# Membaca gambar makanan
image = cv2.imread("nasi_goreng.jpg")

if image is None:
    print("Gambar tidak ditemukan!")
    print("Pastikan contoh_makanan.jpg ada di folder utama.")
    exit()

# Mengubah BGR menjadi RGB
image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

# Memproses gambar
processed = preprocess_image(image_rgb)

# Mengembalikan hasil untuk ditampilkan
preview = make_preview(processed)

# Menampilkan informasi gambar
print("Ukuran gambar asli:", image.shape)
print("Ukuran hasil preprocessing:", processed.shape)
print("Nilai piksel minimum:", processed.min())
print("Nilai piksel maksimum:", processed.max())

# Menyimpan hasil
preview_bgr = cv2.cvtColor(
    preview,
    cv2.COLOR_RGB2BGR
)

cv2.imwrite(
    "hasil_preprocessing.jpg",
    preview_bgr
)

print("Preprocessing berhasil!")
