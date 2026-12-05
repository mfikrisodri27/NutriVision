
from pathlib import Path
import shutil

# Lokasi dataset asli dan hasil penyaringan
SOURCE = Path("dataset")
OUTPUT = Path("filtered_dataset")

# ID kelas asli menjadi ID kelas baru
CLASS_MAP = {
    21: 0,  # ayam goreng
    39: 1,  # mie goreng
    40: 2,  # nasi goreng
    42: 3,  # nasi putih
    61: 4,  # telur dadar
    60: 5   # telur ceplok
}

CLASS_NAMES = [
    "ayam_goreng",
    "mie_goreng",
    "nasi_goreng",
    "nasi_putih",
    "telur_dadar",
    "telur_ceplok"
]

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]

# Pastikan dataset asli tersedia
if not SOURCE.exists():
    raise FileNotFoundError("Folder dataset tidak ditemukan!")

# Hapus hasil penyaringan lama agar tidak tercampur
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

# Memproses train, valid, dan test
for split in ["train", "valid", "test"]:

    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    output_images = OUTPUT / split / "images"
    output_labels = OUTPUT / split / "labels"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_labels = 0

    if not image_dir.exists() or not label_dir.exists():
        print(f"Folder {split} tidak ditemukan!")
        continue

    for image_path in image_dir.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = label_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            continue

        new_annotations = []

        with open(label_path, "r", encoding="utf-8") as file:

            for line in file:

                parts = line.strip().split()

                # Format YOLO detection terdiri dari 5 kolom
                if len(parts) != 5:
                    continue

                try:
                    old_class = int(float(parts[0]))
                except ValueError:
                    continue

                # Ambil hanya enam kelas pilihan
                if old_class in CLASS_MAP:

                    parts[0] = str(CLASS_MAP[old_class])

                    new_annotations.append(
                        " ".join(parts)
                    )

        # Lewati gambar tanpa kelas yang dipilih
        if not new_annotations:
            continue

        # Salin gambar
        shutil.copy2(
            image_path,
            output_images / image_path.name
        )

        # Simpan anotasi baru
        with open(
            output_labels / (image_path.stem + ".txt"),
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "\n".join(new_annotations) + "\n"
            )

        total_images += 1
        total_labels += len(new_annotations)

    print(f"\n{split.upper()}")
    print("Jumlah gambar:", total_images)
    print("Jumlah objek:", total_labels)

# Membuat konfigurasi YAML baru
yaml_content = f"""path: {OUTPUT.resolve().as_posix()}
train: train/images
val: valid/images
test: test/images

nc: 6
names: {CLASS_NAMES}
"""

with open(
    OUTPUT / "data.yaml",
    "w",
    encoding="utf-8"
) as file:
    file.write(yaml_content)

print("\n================================")
print("PENYARINGAN DATASET SELESAI!")
print("Jumlah kelas:", len(CLASS_NAMES))
print("Dataset tersimpan di:", OUTPUT.resolve())
print("================================")
