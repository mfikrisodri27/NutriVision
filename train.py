
from pathlib import Path
import json
import tensorflow as tf
from tensorflow.keras import layers, models

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 12
SEED = 42

if not any(p.is_dir() for p in DATA_DIR.iterdir()):
    raise SystemExit("Folder dataset masih kosong. Buat subfolder per kelas dan isi gambar terlebih dahulu.")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE
)
class_names = train_ds.class_names
(MODEL_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Transfer learning: MobileNetV2 sebagai ekstraktor fitur, lalu classifier dilatih pada dataset makanan.
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMAGE_SIZE + (3,), include_top=False, weights="imagenet"
)
base_model.trainable = False

inputs = layers.Input(shape=IMAGE_SIZE + (3,))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
loss, accuracy = model.evaluate(val_ds, verbose=0)
print(f"Akurasi validasi: {accuracy * 100:.2f}%")
model.save(MODEL_DIR / "food_classifier.keras")
print("Model tersimpan di models/food_classifier.keras")
