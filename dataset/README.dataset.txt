# indonesian combination food > Version 1
https://universe.roboflow.com/syahrialjsinaga/indonesian-combination-food-yesto

Provided by a Roboflow user
License: CC BY 4.0

### 📖 **Deskripsi Singkat**

Proyek **Indonesian Combination Food** adalah dataset dan model deteksi objek untuk berbagai kombinasi makanan Indonesia, didesain khusus untuk mendukung aplikasi pengenalan makanan, edukasi gizi, dan solusi tracking nutrisi berbasis AI. Dataset ini terdiri dari 777 gambar beranotasi dengan 50+ kelas makanan-minuman khas Indonesia.

---

### 📊 **Hasil Training & Evaluasi Model**

Model dilatih menggunakan Roboflow 3.0 Object Detection (Fast), versi dataset 2025-06-17.

* **mAP\@50:** 81.4%
* **Precision:** 76.4%
* **Recall:** 76.6%
* **Jumlah kelas:** 50+
* **Jumlah gambar:** 777

#### 📈 **Insight dari Training**

* **Loss train** (box, cls, dfl): konsisten turun tajam di awal, lalu stabil di bawah 1.0, menandakan proses konvergen.
* **Loss validasi**: lebih fluktuatif, kemungkinan karena variasi data, tapi masih dalam rentang wajar.
* **Precision & Recall** cenderung stabil di 0.7–0.8.
* **mAP50**: Mendekati 80%, menandakan model cukup baik dalam mendeteksi berbagai makanan dengan threshold IoU 50%.

#### 📑 **Rerata Akurasi Per Kelas (mAP50)**

* Banyak kelas mencapai **100%** (capcay, ikan bakar, ikan goreng, kari kentang, kentang goreng, mie goreng, nasi goreng, tumis kangkung, dll).
* Kelas dengan akurasi tinggi: **telur balado (100%)**, **telur ceplok (97%)**, **donat (95%)**, **nasi putih (92%)**.
* Kelas dengan akurasi sedang-rendah: **bakso (55%)**, **perkedel (44%)**, **pisang (0%)**, **sambal kentang (12%)**.
* Model masih perlu data tambahan untuk kelas minor agar prediksi lebih merata.

---

### 🏷️ **Daftar Kelas**

Beberapa kelas utama:

* Nasi putih, nasi goreng, ayam goreng, ayam bakar, telur balado, tempe goreng, tahu goreng, lalapan, mie goreng, sambal, soto, es teh, dll.
  *(Total kelas: 50+ — lihat daftar lengkap di tab “Classes & Tags”)*

---

### 🚀 **Cara Pakai**

* Download dataset & model langsung dari Roboflow Universe.
* Model siap di-deploy via API Roboflow, bisa diintegrasikan dengan aplikasi web/mobile.
* Notebook inference tersedia di [Github Nutrify](https://github.com/arknsa/nutrify).

---

### 🧑‍💻 **Kontribusi & Saran**

* Terbuka untuk kolaborasi, penambahan data/kelas, maupun labeling ulang!
* Panduan labeling: bounding box rapi, objek terlihat jelas, kelas sesuai daftar.
* Kirim feedback atau issue ke [Github Nutrify](https://github.com/arknsa/nutrify).

---

### 📞 **Kontak**

* Kelompok 6 Machine Learning SD-A1
* [Project di Github](https://github.com/arknsa/nutrify)
* [Roboflow Universe Link](https://universe.roboflow.com/machinelearning-4tyun/indonesian-combination-food)

---

> **Catatan:**
> Model cocok digunakan untuk riset, edukasi, demo aplikasi diet/nutrisi, maupun pengembangan solusi kesehatan berbasis AI.
> Pengembangan lanjutan diharapkan memperbaiki akurasi kelas minor dan menambah ragam data dari berbagai sumber.

---
