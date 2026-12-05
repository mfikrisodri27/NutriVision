from pathlib import Path
import sqlite3
import json
from datetime import datetime
from io import BytesIO
import streamlit as st
import pandas as pd
from PIL import Image
from ultralytics import YOLO

# =========================================================
# NUTRIVISION - FOOD DETECTION & NUTRITION ESTIMATION
# =========================================================

st.set_page_config(
    page_title="NutriVision | Food Nutrition Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------- PATHS -------------------------
BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets" / "makanan"

# Sesuaikan MODEL_PATH jika lokasi best.pt berbeda.
MODEL_CANDIDATES = [
    BASE_DIR / "runs" / "detect" / "train-2" / "weights" / "best.pt",
    BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt",
    BASE_DIR / "best.pt",
]

MODEL_PATH = next((p for p in MODEL_CANDIDATES if p.exists()), MODEL_CANDIDATES[0])
DB_PATH = BASE_DIR / "nutrivision.db"


# ------------------------- FOOD DATA ---------------------
# Nilai gizi adalah estimasi referensi per 100 gram.
# Nilai dapat berbeda menurut resep, minyak, bahan, dan porsi.
FOOD_DATA = {
    "ayam goreng": {
        "label": "Ayam Goreng", "image": "ayam_goreng.jpeg",
        "kcal": 260, "protein":              25.0, "carbs": 8.0, "fat": 14.0,
        "serving": 100
    },
    "mie goreng": {
        "label": "Mie Goreng", "image": "mie_goreng.jpg",
        "kcal": 220, "protein": 6.0, "carbs": 30.0, "fat": 8.0,
        "serving": 100
    },
    "nasi goreng": {
        "label": "Nasi Goreng", "image": "nasi_goreng.jpeg",
        "kcal": 180, "protein": 5.0, "carbs": 28.0, "fat": 5.0,
        "serving": 100
    },
    "nasi putih": {
        "label": "Nasi Putih", "image": "nasi_putih.jpeg",
        "kcal": 130, "protein": 2.7, "carbs": 28.0, "fat": 0.3,
        "serving": 100
    },
    "telur dadar": {
        "label": "Telur Dadar", "image": "telur_dadar.jpeg",
        "kcal": 190, "protein": 11.0, "carbs": 2.0, "fat": 15.0,
        "serving": 100
    },
    "telur ceplok": {
        "label": "Telur Ceplok", "image": "telur_ceplok.jpeg",
        "kcal": 196, "protein": 13.0, "carbs": 1.0, "fat": 15.0,
        "serving": 100
    },
}

# Normalisasi nama kelas dari model/data.yaml ke nama pada tabel gizi.
ALIASES = {
    "ayam_goreng": "ayam goreng",
    "mie_goreng": "mie goreng",
    "nasi_goreng": "nasi goreng",
    "nasi_putih": "nasi putih",
    "telur_dadar": "telur dadar",
    "telur_ceplok": "telur ceplok",
}

# ------------------------- STYLE -------------------------
st.markdown("""
<style>
:root {
    --bg: #0B1220;
    --panel: #111C2E;
    --card: #17243A;
    --border: #334B6C;
    --text: #F1F5F9;
    --muted: #94A3B8;
    --blue: #3B82F6;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
    background: var(--panel) !important;
}
[data-testid="stSidebar"] * { color: #E2E8F0; }
h1, h2, h3, h4 { color: #F8FAFC !important; }
p, label, li { color: #CBD5E1; }
.st-key-topnav {
    background: #111C2E;
    border: 1px solid #334B6C;
    border-radius: 14px;
    padding: 12px 18px;
    margin: 4px 0 22px 0;
}
.st-key-topnav [data-testid="stRadio"] {
    margin: 0;
}
.st-key-topnav [role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
}
.st-key-topnav [role="radio"] {
    background: #17243A;
    border: 1px solid #334B6C;
    border-radius: 9px;
    padding: 7px 13px;
}
.st-key-topnav [role="radio"][aria-checked="true"] {
    background: #1D4ED8;
    border-color: #3B82F6;
}
.hero {
    background: linear-gradient(115deg, #15345E, #1D4ED8);
    border: 1px solid #315A99; border-radius: 18px;
    padding: 28px 30px; margin-bottom: 24px;
}
.hero h1 { color: white !important; margin: 0 0 8px 0; }
.hero p { color: #DBEAFE !important; margin: 4px 0; }
.st-key-food_card_0, .st-key-food_card_1, .st-key-food_card_2,
.st-key-food_card_3, .st-key-food_card_4, .st-key-food_card_5 {
    background: #17243A;
    border: 1px solid #334B6C;
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 16px;
    min-height: 265px;
}
.st-key-food_card_0 [data-testid="stImage"] img,
.st-key-food_card_1 [data-testid="stImage"] img,
.st-key-food_card_2 [data-testid="stImage"] img,
.st-key-food_card_3 [data-testid="stImage"] img,
.st-key-food_card_4 [data-testid="stImage"] img,
.st-key-food_card_5 [data-testid="stImage"] img {
    width: 100%;
    height: 165px;
    object-fit: cover;
    border-radius: 9px;
}
.food-name { color: #F1F5F9; font-weight: 700; font-size: 16px; margin-top: 8px; }
.food-sub { color: #94A3B8; font-size: 12px; margin-top: 3px; }
.food-placeholder {
    height: 165px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    background: #203550;
    border: 1px dashed #496487;
    border-radius: 9px;
    color: #CBD5E1;
    padding: 12px;
    box-sizing: border-box;
}
.info-box {
    background: #17243A; border: 1px solid #334B6C;
    border-radius: 13px; padding: 16px; margin-bottom: 12px;
}
.small-muted { color: #94A3B8; font-size: 12px; }
div[data-testid="stMetric"] {
    background: #17243A; border: 1px solid #334B6C;
    border-radius: 12px; padding: 14px;
}
[data-testid="stMetricLabel"] { color: #94A3B8 !important; }
[data-testid="stMetricValue"] { color: #60A5FA !important; }
.stButton button, .stDownloadButton button {
    background: #2563EB !important; color: white !important;
    border: 1px solid #3B82F6 !important; border-radius: 9px !important;
}
.stTextInput input, .stNumberInput input, [data-baseweb="select"] > div {
    background: #17243A !important; color: #F8FAFC !important;
}
[data-testid="stFileUploader"] {
    background: #17243A; border: 1px dashed #3B82F6; border-radius: 12px;
}
[data-testid="stExpander"] { background: #17243A; border: 1px solid #334B6C; }
hr { border-color: #334B6C !important; }
</style>
""", unsafe_allow_html=True)

# ------------------------- HELPERS -----------------------
@st.cache_resource
def load_model(model_path_string):
    return YOLO(model_path_string)

def normalize_class_name(name):
    clean = str(name).strip().lower().replace("-", " ").replace("_", " ")
    clean = " ".join(clean.split())
    return ALIASES.get(clean.replace(" ", "_"), clean)

def get_class_name(model, class_id):
    names = model.names
    if isinstance(names, dict):
        return str(names.get(int(class_id), f"kelas_{class_id}"))
    if isinstance(names, (list, tuple)) and int(class_id) < len(names):
        return str(names[int(class_id)])
    return f"kelas_{class_id}"

def nutrition_for(class_name, portion_grams):
    key = normalize_class_name(class_name)
    item = FOOD_DATA.get(key)
    if item is None:
        return None
    factor = float(portion_grams) / 100.0
    return {
        "Makanan": item["label"],
        "Porsi (gram)": float(portion_grams),
        "Kalori (kkal)": round(item["kcal"] * factor, 1),
        "Protein (g)": round(item["protein"] * factor, 1),
        "Karbohidrat (g)": round(item["carbs"] * factor, 1),
        "Lemak (g)": round(item["fat"] * factor, 1),
    }

def init_history_db():
    """Membuat database riwayat secara otomatis jika belum tersedia."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analyzed_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                detection_count INTEGER NOT NULL,
                nutrition_json TEXT NOT NULL,
                totals_json TEXT NOT NULL
            )
        """)
        conn.commit()


def save_analysis_history(filename, detections, totals):
    """Menyimpan satu hasil analisis ke SQLite."""
    rows = [d["nutrition"] for d in detections if d.get("nutrition") is not None]
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT INTO analysis_history
               (analyzed_at, filename, detection_count, nutrition_json, totals_json)
               VALUES (?, ?, ?, ?, ?)""",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                str(filename),
                len(detections),
                json.dumps(rows, ensure_ascii=False),
                json.dumps(totals, ensure_ascii=False),
            ),
        )
        conn.commit()


def load_analysis_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            """SELECT id, analyzed_at AS 'Waktu Analisis',
                      filename AS 'Nama File',
                      detection_count AS 'Jumlah Objek',
                      nutrition_json, totals_json
               FROM analysis_history ORDER BY id DESC""",
            conn,
        )


def create_pdf_report(filename, detections, totals):
    """Membuat laporan PDF; ReportLab dimuat hanya saat fitur dipakai."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError as exc:
        raise RuntimeError(
            "Library PDF belum terpasang. Jalankan: python -m pip install reportlab"
        ) from exc

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=1.7*cm, leftMargin=1.7*cm,
        topMargin=1.7*cm, bottomMargin=1.7*cm
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Laporan Analisis NutriVision", styles["Title"]),
        Spacer(1, 8),
        Paragraph(f"Nama gambar: {filename}", styles["Normal"]),
        Paragraph(
            f"Waktu laporan: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            styles["Normal"]
        ),
        Spacer(1, 14),
        Paragraph("Hasil Deteksi dan Estimasi Gizi", styles["Heading2"]),
    ]
    table_data = [["Makanan", "Porsi (g)", "Kalori (kkal)", "Protein (g)", "Karbo (g)", "Lemak (g)"]]
    for det in detections:
        n = det.get("nutrition")
        if n:
            table_data.append([
                n["Makanan"], n["Porsi (gram)"], n["Kalori (kkal)"],
                n["Protein (g)"], n["Karbohidrat (g)"], n["Lemak (g)"]
            ])
    if len(table_data) == 1:
        table_data.append(["Tidak ada data gizi", "-", "-", "-", "-", "-"])
    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([table, Spacer(1, 14), Paragraph("Total Estimasi Gizi", styles["Heading2"])])
    total_data = [["Komponen", "Estimasi"]] + [[k, f"{v}"] for k, v in totals.items()]
    total_table = Table(total_data, colWidths=[7*cm, 7*cm])
    total_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DBEAFE")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([
        total_table, Spacer(1, 14),
        Paragraph(
            "Catatan: angka gizi merupakan estimasi dari database referensi per 100 gram "
            "dikalikan asumsi porsi. Sistem tidak mengukur berat makanan secara otomatis "
            "dan hasil bukan pengukuran laboratorium.", styles["Italic"]
        )
    ])
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def show_nutrition_recommendations(totals):
    """Menampilkan saran informasi umum berdasarkan komposisi hasil estimasi."""
    st.markdown("#### Informasi dan Saran Gizi")
    st.caption("Saran berikut bersifat edukasi umum, bukan diagnosis atau rekomendasi medis.")
    tips = []
    if totals["Protein (g)"] < 10:
        tips.append("Estimasi protein pada porsi terdeteksi relatif rendah; variasikan menu dengan sumber protein seperti telur, ikan, tahu, atau tempe.")
    else:
        tips.append("Menu terdeteksi menyumbang protein. Variasikan sumber protein dalam pola makan sehari-hari.")
    if totals["Karbohidrat (g)"] > 60:
        tips.append("Estimasi karbohidrat cukup besar pada porsi yang dimasukkan; perhatikan ukuran porsi dan imbangi dengan sayuran.")
    else:
        tips.append("Perkiraan karbohidrat pada hasil ini tidak terlalu tinggi; kebutuhan tiap orang dapat berbeda.")
    if totals["Lemak (g)"] > 20:
        tips.append("Estimasi lemak relatif tinggi; variasikan metode memasak, misalnya rebus, kukus, atau panggang.")
    else:
        tips.append("Estimasi lemak pada hasil ini relatif moderat berdasarkan database aplikasi.")
    for tip in tips:
        st.write(f"• {tip}")


# Inisialisasi riwayat sekali saat aplikasi berjalan.
init_history_db()

def render_food_gallery():
    st.subheader("Kelas Makanan yang Didukung")
    st.caption("Enam kelas makanan yang digunakan pada model deteksi NutriVision.")

    cols = st.columns(3, gap="medium")
    for idx, (key, item) in enumerate(FOOD_DATA.items()):
        with cols[idx % 3]:
            # Native Streamlit container: avoids broken/empty HTML wrapper boxes.
            with st.container(border=True, key=f"food_card_{idx}"):
                image_path = ASSET_DIR / item["image"]

                if image_path.exists():
                    st.image(str(image_path), use_container_width=True)
                else:
                    st.markdown(
                        f'<div class="food-placeholder">'
                        f'Foto belum tersedia<br><small>{item["image"]}</small>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                st.markdown(
                    f'<div class="food-name">{item["label"]}</div>'
                    f'<div class="food-sub">Food Detection Class {idx + 1}</div>',
                    unsafe_allow_html=True
                )

def render_hero():
    st.markdown("""
    <div class="hero">
        <h1>🔬 NutriVision</h1>
        <p><b>FOOD NUTRITION DETECTION SYSTEM</b></p>
        <p>Implementasi Pengolahan Citra Digital untuk Identifikasi Jenis
        Makanan dan Estimasi Kandungan Gizi Berbasis Image Processing</p>
    </div>
    """, unsafe_allow_html=True)

# ------------------------- SIDEBAR -----------------------
with st.sidebar:
    st.markdown("## 🔬 NutriVision")
    st.caption("Academic Food Analysis System")
    st.divider()
    st.markdown("### Pengaturan Model")
    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05, max_value=0.95, value=0.25, step=0.05
    )
    st.caption("Model: YOLOv8")
    st.caption("Jumlah kelas target: 6")
    st.divider()
    st.markdown("### Estimasi Porsi")
    portion = st.number_input(
        "Asumsi porsi per objek (gram)",
        min_value=10, max_value=1000, value=100, step=10
    )
    st.caption("Porsi merupakan asumsi pengguna, bukan hasil pengukuran volume otomatis.")

# ------------------------- TOP NAVIGATION ----------------
# Gunakan container Streamlit asli agar tidak muncul kotak kosong.
with st.container(key="topnav"):
    page = st.radio(
        "Navigasi",
        ["Dashboard", "Analisis Makanan", "Riwayat Analisis", "Informasi Sistem"],
        horizontal=True,
        label_visibility="collapsed",
        key="top_navigation"
    )

# ------------------------- MODEL STATUS ------------------
model = None
model_error = None
if MODEL_PATH.exists():
    try:
        model = load_model(str(MODEL_PATH))
    except Exception as exc:
        model_error = str(exc)
else:
    model_error = (
        f"File model tidak ditemukan. Lokasi yang dicari: {MODEL_PATH}. "
        "Sesuaikan MODEL_CANDIDATES pada bagian awal app.py."
    )

# ------------------------- DASHBOARD ----------------------
if page == "Dashboard":
    render_hero()

    st.title("Dashboard")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model Deteksi", "YOLOv8")
    with col2:
        st.metric("Jumlah Kelas", "6")
    with col3:
        st.metric("Metode", "Image Processing")

    if model is not None:
        st.success("Model YOLOv8 berhasil dimuat.")
    else:
        st.warning(model_error)

    st.divider()
    render_food_gallery()

# ------------------------- FOOD ANALYSIS ------------------
elif page == "Analisis Makanan":
    render_hero()
    st.title("Analisis Makanan")
    st.write("Unggah foto makanan untuk mendeteksi kelas makanan menggunakan YOLOv8.")

    uploaded_file = st.file_uploader(
        "Pilih gambar makanan",
        type=["jpg", "jpeg", "png", "webp"],
        help="Gunakan gambar makanan yang jelas dan tidak terlalu gelap."
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        left, right = st.columns(2)
        with left:
            st.markdown("#### Gambar Input")
            st.image(image, use_container_width=True)

        if st.button("🔍 Analisis Makanan", use_container_width=True):
            if model is None:
                st.error(model_error or "Model belum berhasil dimuat.")
            else:
                with st.spinner("Model sedang mendeteksi makanan..."):
                    try:
                        results = model.predict(
                            source=image,
                            conf=confidence,
                            verbose=False
                        )
                        result = results[0]
                        annotated_bgr = result.plot()
                        annotated_rgb = annotated_bgr[:, :, ::-1]

                        detections = []
                        if result.boxes is not None:
                            for box in result.boxes:
                                class_id = int(box.cls[0].item())
                                conf_score = float(box.conf[0].item())
                                class_name = get_class_name(model, class_id)
                                nutrition = nutrition_for(class_name, portion)

                                detections.append({
                                    "class_id": class_id,
                                    "class_name": class_name,
                                    "confidence": conf_score,
                                    "nutrition": nutrition
                                })

                        st.session_state["last_annotated"] = annotated_rgb
                        st.session_state["last_detections"] = detections
                        st.session_state["last_filename"] = uploaded_file.name
                        known_now = [d["nutrition"] for d in detections if d["nutrition"] is not None]
                        totals_now = {
                            "Kalori (kkal)": round(sum(x["Kalori (kkal)"] for x in known_now), 1),
                            "Protein (g)": round(sum(x["Protein (g)"] for x in known_now), 1),
                            "Karbohidrat (g)": round(sum(x["Karbohidrat (g)"] for x in known_now), 1),
                            "Lemak (g)": round(sum(x["Lemak (g)"] for x in known_now), 1),
                        }
                        save_analysis_history(uploaded_file.name, detections, totals_now)
                        st.session_state["last_totals"] = totals_now
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat analisis: {exc}")

    if "last_annotated" in st.session_state:
        st.divider()
        st.subheader("Hasil Deteksi")
        st.markdown("#### Hasil YOLOv8")
        # Samakan lebar output dengan kolom Gambar Input (setengah halaman).
        output_col, _ = st.columns(2)
        with output_col:
            st.image(
                st.session_state["last_annotated"],
                use_container_width=True
            )

        # Ringkasan deteksi dipindahkan ke bawah gambar hasil deteksi.
        detections = st.session_state["last_detections"]
        st.markdown("#### Ringkasan Deteksi")
        if not detections:
            st.info("Tidak ada objek yang terdeteksi. Coba gambar lain atau turunkan confidence threshold.")
        else:
            st.metric("Jumlah objek terdeteksi", len(detections))
            for i, det in enumerate(detections, start=1):
                st.markdown(
                    f"**{i}. {det['class_name']}** — "
                    f"confidence {det['confidence']:.1%}"
                )
                if det["nutrition"] is None:
                    st.caption("Data estimasi gizi untuk kelas ini belum tersedia.")
                else:
                    n = det["nutrition"]
                    st.caption(
                        f"{n['Porsi (gram)']:.0f} g · "
                        f"{n['Kalori (kkal)']} kkal · "
                        f"Protein {n['Protein (g)']} g · "
                        f"Karbohidrat {n['Karbohidrat (g)']} g · "
                        f"Lemak {n['Lemak (g)']} g"
                    )

            known = [d["nutrition"] for d in detections if d["nutrition"] is not None]
            if known:
                totals = {
                    "Kalori (kkal)": round(sum(x["Kalori (kkal)"] for x in known), 1),
                    "Protein (g)": round(sum(x["Protein (g)"] for x in known), 1),
                    "Karbohidrat (g)": round(sum(x["Karbohidrat (g)"] for x in known), 1),
                    "Lemak (g)": round(sum(x["Lemak (g)"] for x in known), 1),
                }
                st.divider()
                st.markdown("#### Total Estimasi Gizi")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Kalori", f"{totals['Kalori (kkal)']} kkal")
                m2.metric("Protein", f"{totals['Protein (g)']} g")
                m3.metric("Karbohidrat", f"{totals['Karbohidrat (g)']} g")
                m4.metric("Lemak", f"{totals['Lemak (g)']} g")

                nutrition_df = pd.DataFrame(known)
                st.markdown("#### Tabel Estimasi per Objek")
                st.dataframe(nutrition_df, use_container_width=True, hide_index=True)

                # Grafik kandungan gizi
                st.markdown("#### Grafik Kandungan Gizi")
                chart_df = pd.DataFrame({
                    "Komponen": ["Kalori (kkal)", "Protein (g)", "Karbohidrat (g)", "Lemak (g)"],
                    "Jumlah": [totals[k] for k in ["Kalori (kkal)", "Protein (g)", "Karbohidrat (g)", "Lemak (g)"]],
                }).set_index("Komponen")
                st.bar_chart(chart_df, use_container_width=True)

                # Rekomendasi informasi gizi
                show_nutrition_recommendations(totals)

                # Tombol unduh CSV hasil estimasi dihapus dan diganti laporan PDF.
                try:
                    pdf_data = create_pdf_report(
                        st.session_state.get("last_filename", "gambar_makanan"),
                        detections,
                        totals
                    )
                    st.download_button(
                        "📄 Unduh Analisis PDF",
                        data=pdf_data,
                        file_name="analisis_nutrivision.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except RuntimeError as pdf_error:
                    st.warning(str(pdf_error))

        st.caption(
            "Catatan: estimasi gizi dihitung dari nilai referensi per 100 gram "
            "dan asumsi porsi yang dipilih. Sistem deteksi gambar tidak mengukur "
            "berat makanan secara otomatis; hasil bukan pengukuran laboratorium."
        )

# ------------------------- ANALYSIS HISTORY ---------------
elif page == "Riwayat Analisis":
    render_hero()
    st.title("Riwayat Analisis")
    st.write("Daftar analisis yang pernah dilakukan pada aplikasi ini.")
    history_df = load_analysis_history()
    if history_df.empty:
        st.info("Belum ada riwayat analisis. Silakan lakukan analisis makanan terlebih dahulu.")
    else:
        display_df = history_df.drop(columns=["totals_json", "nutrition_json"])
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        selected_id = st.selectbox("Pilih riwayat untuk melihat ringkasan", history_df["id"].tolist())
        selected = history_df[history_df["id"] == selected_id].iloc[0]
        try:
            selected_totals = json.loads(selected["totals_json"])
            st.markdown("#### Ringkasan Kandungan Gizi")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Kalori", f"{selected_totals.get('Kalori (kkal)', 0)} kkal")
            c2.metric("Protein", f"{selected_totals.get('Protein (g)', 0)} g")
            c3.metric("Karbohidrat", f"{selected_totals.get('Karbohidrat (g)', 0)} g")
            c4.metric("Lemak", f"{selected_totals.get('Lemak (g)', 0)} g")
        except (TypeError, json.JSONDecodeError):
            st.warning("Ringkasan riwayat ini tidak dapat dibaca.")
        # Unduh laporan PDF untuk riwayat yang sedang dipilih.
        try:
            saved_rows = json.loads(selected["nutrition_json"])
            selected_detections = [
                {"nutrition": row} for row in saved_rows
            ]
            history_pdf = create_pdf_report(
                selected["Nama File"],
                selected_detections,
                selected_totals
            )
            st.download_button(
                "📄 Unduh Analisis PDF",
                data=history_pdf,
                file_name=f"analisis_nutrivision_{selected_id}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except (TypeError, json.JSONDecodeError, RuntimeError) as pdf_error:
            st.warning(f"Laporan PDF belum dapat dibuat: {pdf_error}")
        if st.button("Hapus Semua Riwayat", type="secondary"):
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("DELETE FROM analysis_history")
                conn.commit()
            st.success("Riwayat analisis berhasil dihapus.")
            st.rerun()

# ------------------------- SYSTEM INFORMATION -------------
elif page == "Informasi Sistem":
    render_hero()
    st.title("Informasi Sistem")

    st.subheader("Deskripsi Penelitian")
    st.write(
        "NutriVision merupakan aplikasi pengolahan citra digital untuk "
        "mengidentifikasi jenis makanan menggunakan YOLOv8 dan menampilkan "
        "estimasi kandungan gizi berdasarkan tabel referensi nutrisi."
    )

    st.subheader("Spesifikasi Sistem")
    specs = pd.DataFrame([
        ["Framework aplikasi", "Streamlit"],
        ["Model deteksi", "YOLOv8"],
        ["Metode", "Object Detection / Image Processing"],
        ["Jumlah kelas", "6"],
        ["Bahasa pemrograman", "Python"],
        ["Estimasi gizi", "Kalori, protein, karbohidrat, lemak"],
    ], columns=["Komponen", "Teknologi"])
    st.dataframe(specs, use_container_width=True, hide_index=True)

    st.subheader("Kelas Makanan")
    for item in FOOD_DATA.values():
        st.write(f"• {item['label']}")

    st.info(
        "Nilai gizi merupakan estimasi berdasarkan referensi per 100 gram. "
        "Nilai aktual bergantung pada resep, bahan, cara memasak, dan ukuran porsi."
    )

# ------------------------- FOOTER -------------------------
st.divider()
st.markdown(
    '<p style="text-align:center;color:#64748B;font-size:12px;">'
    'NutriVision | Academic Food Analysis System'
    '</p>',
    unsafe_allow_html=True
)
