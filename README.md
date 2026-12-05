# 🍽️ NutriVision
### Sistem Identifikasi Makanan dan Estimasi Kandungan Gizi

NutriVision merupakan aplikasi pembelajaran Pengolahan Citra Digital yang dikembangkan menggunakan **Python, OpenCV, TensorFlow/Keras, dan Streamlit**.

Aplikasi ini dirancang untuk mengidentifikasi jenis makanan melalui gambar dan memberikan estimasi kandungan gizi berdasarkan database nutrisi lokal.

---

## ✨ Fitur Utama

- **Upload Gambar:** Mengunggah foto makanan untuk dianalisis.
- **Preprocessing Citra:** Resize gambar menjadi 224 × 224 piksel dan normalisasi piksel.
- **Klasifikasi Makanan:** Mengidentifikasi jenis makanan menggunakan transfer learning MobileNetV2.
- **Estimasi Kandungan Gizi:** Menampilkan estimasi kalori, protein, karbohidrat, dan lemak berdasarkan database lokal.

---

## 🛠️ Teknologi yang Digunakan

- Python
- OpenCV
- TensorFlow / Keras
- Streamlit
- NumPy
- Pillow

---

## 🚀 Instalasi dan Persiapan

### 1. Persiapan Lingkungan

Disarankan menggunakan Python versi 3.10 atau 3.11.

Buka terminal pada folder proyek, kemudian buat virtual environment:

```bash
python -m venv venv
```

Aktifkan virtual environment di Windows:

**PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Command Prompt:**

```bash
venv\Scripts\activate
```

### 2. Instalasi Library

Perbarui pip:

```bash
python -m pip install --upgrade pip
```

Kemudian instal seluruh library:

```bash
pip install -r requirements.txt
```

---

## 📂 Persiapan Dataset

Buat folder untuk setiap kelas makanan di dalam direktori `dataset`.

Contoh struktur folder:

```text

dataset/
│
├── nasi_goreng/
├── mie_goreng/
├── nasi_putih/
├── ayam_goreng/
├── telur_dadar/
└── telur_ceplok/
```

Masukkan foto makanan yang sesuai ke dalam masing-masing folder.

Untuk pelatihan awal, disarankan menggunakan minimal 50–100 foto per kelas dengan variasi:

- Sudut pengambilan gambar.
- Pencahayaan.
- Jenis piring.
- Latar belakang.
- Posisi makanan.

Semakin banyak dan beragam dataset, semakin baik potensi hasil pelatihannya.

**Catatan:** Jangan mencampurkan foto dari kelas makanan yang berbeda.

Dataset dapat dikumpulkan sendiri atau menggunakan sumber dataset yang memiliki izin penggunaan sesuai ketentuannya.

---

## 🧠 Pelatihan Model

Setelah dataset siap, jalankan perintah berikut:

```bash
python train.py
```

Script akan membagi dataset menjadi:

- 80% data pelatihan (training).
- 20% data validasi (validation).

Bobot awal MobileNetV2 akan diunduh saat pertama kali dijalankan sehingga koneksi internet diperlukan.

Hasil model yang telah dilatih akan disimpan di dalam folder:

```text
models/
```

---

## ▶️ Menjalankan Aplikasi

Setelah model selesai dilatih, jalankan aplikasi menggunakan perintah:

```bash
streamlit run app.py
```

Aplikasi akan terbuka secara otomatis melalui browser.

Selanjutnya, pengguna dapat mengunggah gambar makanan untuk melihat hasil preprocessing, prediksi jenis makanan, dan estimasi kandungan gizinya.

---

## ➕ Menambahkan Jenis Makanan Baru

Untuk menambahkan kelas makanan baru, lakukan langkah berikut:

1. Buat folder kelas baru di dalam direktori `dataset/`.
2. Masukkan foto makanan sesuai kelas tersebut.
3. Tambahkan data nutrisi dengan kunci yang sama di `data/nutrition.json`.
4. Jalankan kembali proses pelatihan model:

```bash
python train.py
```

---

## 📊 Catatan Ilmiah dan Batasan Sistem

Beberapa hal yang perlu diperhatikan dalam penggunaan aplikasi:

- Model mengklasifikasikan jenis makanan, bukan mengukur kandungan zat gizi secara langsung dari piksel gambar.
- Nilai gizi dicocokkan dari database berdasarkan kelas makanan dan porsi standar.
- Ukuran porsi, resep, minyak, saus, dan bahan tambahan dapat memengaruhi nilai gizi secara signifikan.
- Angka pada database merupakan contoh estimasi untuk demonstrasi.
- Data nutrisi perlu diverifikasi menggunakan sumber komposisi pangan yang terpercaya sebelum digunakan untuk kesimpulan ilmiah.
- Akurasi model bergantung pada jumlah, kualitas, dan keseimbangan dataset.
- Hasil evaluasi sebaiknya dilaporkan berdasarkan akurasi validasi dari proses pelatihan, bukan menggunakan angka yang dibuat-buat.

---

## 🎓 Tujuan Pengembangan

Proyek ini dikembangkan sebagai implementasi pembelajaran mata kuliah **Pengolahan Citra Digital**, khususnya dalam penerapan preprocessing citra, klasifikasi gambar, dan pemanfaatan teknologi kecerdasan buatan untuk identifikasi makanan.

---

**NutriVision – Food Recognition & Nutrition Estimation**  
*Digital Image Processing Project*