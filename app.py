from __future__ import annotations

import hashlib
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


# ============================================================
# KONFIGURASI
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "best.pt"
MODEL_PATH = Path(os.getenv("YOLO_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
METRICS_PATH = BASE_DIR / "model" / "summary_metrics.csv"
EVALUATION_IMAGE_DIR = BASE_DIR / "assets" / "evaluasi"

st.set_page_config(
    page_title="TomatoCare | Deteksi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CSS: MODERN DASHBOARD, SIDEBAR, KARTU STATISTIK
# ============================================================
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

      :root {
        color-scheme: light;
      }
      html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1e293b;
      }
      [data-testid="stAppViewContainer"] {
        background: #f8fafc;
        color: #1e293b;
      }
      [data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.85);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
      }
      [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e2e8f0;
        color: #1e293b;
      }
      [data-testid="stSidebar"] section { padding-top: 1rem; }
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] .stMarkdown p,
      [data-testid="stSidebar"] .stCaption {
        color: #475569;
      }
      .block-container {
        max-width: 1380px;
        padding-top: 1.75rem;
        padding-bottom: 3rem;
      }

      /* Brand & Sidebar */
      .brand-mark {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 6px 4px 20px 4px;
        border-bottom: 1px solid #f1f5f9;
        margin-bottom: 8px;
      }
      .brand-icon {
        width: 44px;
        height: 44px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 13px;
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.28);
        color: white;
        font-size: 22px;
        flex-shrink: 0;
      }
      .brand-name { font-size: 18px; line-height: 1.2; font-weight: 800; color: #0f172a; letter-spacing: -0.02em; }
      .brand-sub { font-size: 11.5px; color: #64748b; margin-top: 2px; font-weight: 500; }
      .sidebar-section {
        font-size: 11px;
        font-weight: 700;
        color: #94a3b8;
        margin: 16px 0 8px 4px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
      }
      .sidebar-info-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px 14px;
        font-size: 12.5px;
        color: #334155;
        line-height: 1.65;
        margin-bottom: 12px;
      }
      .sidebar-info-card strong { color: #0f172a; }

      /* Sidebar Navigation Buttons */
      [data-testid="stSidebar"] div.stButton > button {
        text-align: left;
        justify-content: flex-start;
        border-radius: 10px;
        padding: 0.58rem 0.85rem;
        font-weight: 500;
        font-size: 14px;
        border: 1px solid transparent;
        transition: all 0.18s ease;
      }
      [data-testid="stSidebar"] div.stButton > button[kind="secondary"],
      [data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] {
        background: transparent;
        color: #475569;
      }
      [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover,
      [data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
        background: #f1f5f9;
        color: #0f172a;
        border-color: #e2e8f0;
      }
      [data-testid="stSidebar"] div.stButton > button[kind="primary"],
      [data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #6d28d9 100%);
        color: #ffffff;
        font-weight: 600;
        border: 0;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
      }

      /* Hero Banner */
      .hero {
        position: relative;
        overflow: hidden;
        padding: 36px 36px 32px 36px;
        border-radius: 20px;
        background:
          radial-gradient(circle at 90% 15%, rgba(167, 139, 250, 0.28) 0%, transparent 45%),
          radial-gradient(circle at 15% 85%, rgba(96, 165, 250, 0.22) 0%, transparent 40%),
          linear-gradient(120deg, #4338ca 0%, #4f46e5 48%, #6d28d9 100%);
        color: #ffffff;
        margin: 0 0 28px 0;
        box-shadow: 0 14px 32px rgba(67, 56, 202, 0.16);
      }
      .hero h1 {
        color: #ffffff !important;
        font-size: clamp(1.75rem, 2.8vw, 2.4rem) !important;
        line-height: 1.2 !important;
        font-weight: 800 !important;
        letter-spacing: -0.025em !important;
        margin: 0 0 10px 0 !important;
      }
      .hero p {
        color: rgba(255, 255, 255, 0.9) !important;
        font-size: 14.5px;
        margin: 0;
        line-height: 1.65;
        max-width: 780px;
      }
      .hero-kicker {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #eef2ff;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        padding: 4px 11px;
        border-radius: 999px;
        margin-bottom: 14px;
      }

      /* Headings & Typography */
      .section-heading {
        color: #0f172a;
        font-size: 19px;
        font-weight: 700;
        letter-spacing: -0.015em;
        margin: 4px 0 14px 0;
      }
      .section-subtitle { color: #64748b; font-size: 13px; margin-top: -8px; margin-bottom: 18px; }
      .muted { color: #64748b; font-size: 13.5px; line-height: 1.55; }

      /* Cards */
      .info-card {
        min-height: 126px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        padding: 18px 20px;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #4f46e5;
        border-radius: 14px;
        background: #ffffff;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
      }
      .info-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
      }
      .info-label { color: #64748b; font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 8px; }
      .info-value { color: #0f172a; font-size: clamp(1.25rem, 1.8vw, 1.55rem); line-height: 1.25; font-weight: 700; overflow-wrap: anywhere; }
      .info-help { color: #94a3b8; font-size: 11.5px; margin-top: 8px; }

      .content-card {
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 20px 22px;
        background: #ffffff;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        color: #334155;
      }
      .step-card {
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 18px 20px;
        background: #ffffff;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        height: 100%;
      }
      .step-title {
        font-size: 15px;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 6px;
      }
      .credit-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #4f46e5;
        border-radius: 14px;
        padding: 20px 22px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        color: #334155;
        line-height: 1.55;
      }
      .credit-kicker {
        font-size: 11px;
        font-weight: 700;
        color: #4f46e5;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 10px;
      }

      /* Streamlit Native Widget Polishing */
      div[data-testid="stMetric"] {
        border: 1px solid #e2e8f0;
        border-top: 3px solid #4f46e5;
        border-radius: 14px;
        padding: 16px 18px;
        background: #ffffff;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
      }
      div[data-testid="stMetricLabel"] { color: #64748b; font-weight: 600; }
      div[data-testid="stMetricValue"] {
        color: #0f172a;
        font-size: 1.45rem;
        white-space: normal;
        overflow-wrap: anywhere;
      }
      div.stButton > button[kind="primary"],
      div.stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(120deg, #4f46e5 0%, #6d28d9 100%);
        border: 0;
        color: #ffffff;
        border-radius: 10px;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.22);
        transition: all 0.18s ease;
      }
      div.stButton > button[kind="primary"]:hover,
      div.stButton > button[data-testid="stBaseButton-primary"]:hover {
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.32);
        transform: translateY(-1px);
      }
      div.stButton > button,
      div.stDownloadButton > button {
        border-radius: 10px;
        font-weight: 500;
      }
      [data-testid="stFileUploader"] {
        border: 1.5px dashed #cbd5e1;
        border-radius: 14px;
        padding: 10px;
        background: #ffffff;
        transition: border-color 0.2s ease;
      }
      [data-testid="stFileUploader"]:hover {
        border-color: #6366f1;
      }
      [data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid #e2e8f0;
      }
      .small-note { color: #64748b; font-size: 12px; text-align: center; padding-top: 4px; }
      hr { border-color: #e2e8f0; }

      @media (max-width: 768px) {
        .block-container { padding: 1rem 1rem 2rem 1rem; }
        .hero { padding: 26px 22px; border-radius: 16px; }
        .info-card { min-height: auto; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# FUNGSI MODEL DAN DATA
# ============================================================
@st.cache_resource(show_spinner="Memuat model YOLO...")
def load_model(model_path: str, modified_time: float) -> YOLO:
    """Muat model sekali dan gunakan ulang selama sesi aplikasi."""
    del modified_time  # Menjadi cache key agar model dimuat ulang saat file berubah.
    return YOLO(model_path)


def get_model_names(model: YOLO) -> dict[int, str]:
    names: Any = model.names
    if isinstance(names, (list, tuple)):
        return {index: str(name) for index, name in enumerate(names)}
    return {int(key): str(value) for key, value in names.items()}


def build_detection_table(result: Any, names: dict[int, str]) -> pd.DataFrame:
    boxes = result.boxes
    columns = ["No", "Kelas penyakit", "Confidence", "X1", "Y1", "X2", "Y2"]
    if boxes is None or len(boxes) == 0:
        return pd.DataFrame(columns=columns)

    class_ids = boxes.cls.detach().cpu().numpy().astype(int)
    confidences = boxes.conf.detach().cpu().numpy()
    coordinates = boxes.xyxy.detach().cpu().numpy()
    rows: list[dict[str, Any]] = []

    for index, (class_id, confidence, xyxy) in enumerate(
        zip(class_ids, confidences, coordinates), start=1
    ):
        x1, y1, x2, y2 = [int(round(value)) for value in xyxy]
        rows.append(
            {
                "No": index,
                "Kelas penyakit": names.get(int(class_id), f"Kelas {class_id}"),
                "Confidence": f"{float(confidence) * 100:.2f}%",
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def make_csv_download(dataframe: pd.DataFrame) -> bytes:
    return dataframe.to_csv(index=False).encode("utf-8-sig")


def read_metrics() -> pd.DataFrame:
    if not METRICS_PATH.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(METRICS_PATH)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


def metric_value(metrics: pd.DataFrame, column: str) -> str:
    if metrics.empty or column not in metrics.columns:
        return "Belum tersedia"
    value = pd.to_numeric(metrics.iloc[0][column], errors="coerce")
    if pd.isna(value):
        return "Belum tersedia"
    return f"{value:.4f}"


def render_hero(title: str, subtitle: str, kicker: str = "TOMATOCARE · COMPUTER VISION") -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-kicker">{kicker}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        f"""
        <div class="info-card">
          <div class="info-label">{label}</div>
          <div class="info-value">{value}</div>
          <div class="info-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MUAT MODEL (TIDAK MENGHENTIKAN HALAMAN LAIN JIKA MODEL ABSEN)
# ============================================================
model: YOLO | None = None
class_names: dict[int, str] = {}
model_error: str | None = None

if MODEL_PATH.is_file():
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        class_names = get_model_names(model)
    except Exception as exc:
        model_error = str(exc)
else:
    model_error = "File model best.pt belum ditemukan di folder model/."

metrics_df = read_metrics()


# ============================================================
# SIDEBAR NAVIGASI DAN PENGATURAN
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
          <div class="brand-icon">🍅</div>
          <div><div class="brand-name">TomatoCare</div>
          <div class="brand-sub">Tomato Disease Detection</div></div>
        </div>
        <div class="sidebar-section">Pengantar</div>
        """,
        unsafe_allow_html=True,
    )
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Beranda"

    def set_active_page(target: str) -> None:
        st.session_state["active_page"] = target

    def sidebar_nav(label: str, target: str, key: str) -> None:
        button_type = "primary" if st.session_state["active_page"] == target else "secondary"
        st.button(
            label,
            key=key,
            type=button_type,
            width="stretch",
            on_click=set_active_page,
            args=(target,),
        )

    sidebar_nav("⌂  Beranda", "Beranda", "nav_home")
    sidebar_nav("▤  Tentang Dataset", "Tentang Dataset", "nav_dataset")
    st.markdown('<div class="sidebar-section">Pengolahan & Model</div>', unsafe_allow_html=True)
    sidebar_nav("▥  Model & Evaluasi", "Model & Evaluasi", "nav_model")
    st.markdown('<div class="sidebar-section">Deteksi & Penerapan</div>', unsafe_allow_html=True)
    sidebar_nav("⌕  Deteksi Gambar", "Deteksi Gambar", "nav_detect")
    page = st.session_state["active_page"]

    st.markdown('<div class="sidebar-section">Pengaturan Global</div>', unsafe_allow_html=True)
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Deteksi dengan confidence di bawah nilai ini tidak akan ditampilkan.",
    )
    image_size = st.select_slider(
        "Ukuran gambar (image size)",
        options=[320, 416, 512, 640, 800, 960, 1280],
        value=640,
    )

    st.divider()
    st.markdown('<div class="sidebar-section" style="margin-top:0">Informasi Model</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-info-card">
          <strong>Algoritma:</strong> YOLO Object Detection<br>
          <strong>Bobot:</strong> <code>model/best.pt</code><br>
          <strong>Input:</strong> JPG, JPEG, PNG
        </div>
        """,
        unsafe_allow_html=True,
    )
    if model is not None:
        st.success("Model siap digunakan", icon="✅")
    else:
        st.warning("Model belum dimuat", icon="⚠️")


# ============================================================
# HALAMAN: BERANDA
# ============================================================
if page == "Beranda":
    render_hero(
        "Deteksi Penyakit Daun Tomat — YOLO",
        "Sistem Computer Vision berbasis web untuk mengenali penyakit pada daun tomat melalui model YOLO Object Detection.",
    )

    left, right = st.columns([1.08, 0.92], gap="large")
    with left:
        st.markdown('<div class="section-heading">Selamat Datang di TomatoCare</div>', unsafe_allow_html=True)
        st.markdown(
            "Aplikasi ini memungkinkan pengguna mengunggah foto daun tomat dan melihat hasil deteksi berupa "
            "lokasi objek (*bounding box*), kelas penyakit, serta nilai *confidence*. Navigasi di sebelah kiri "
            "digunakan untuk melihat informasi dataset, menjalankan deteksi, dan memeriksa evaluasi model."
        )
    with right:
        st.markdown(
            """
            <div class="credit-card">
              <div class="credit-kicker">INFORMASI PROYEK</div>
              <b>Topik:</b><br>Deteksi Penyakit Daun Tomat<br><br>
              <b>Metode:</b><br>YOLO Object Detection<br><br>
              <b>Platform:</b><br>Python · Streamlit · Ultralytics
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading" style="margin-top:28px">Ringkasan Sistem</div>', unsafe_allow_html=True)
    stat1, stat2, stat3, stat4 = st.columns(4)
    with stat1:
        render_info_card("Status model", "Siap" if model is not None else "Belum siap", "Status pemuatan best.pt")
    with stat2:
        render_info_card("Kelas penyakit", str(len(class_names)) if class_names else "—", "Jumlah kelas pada model")
    with stat3:
        render_info_card("mAP50", metric_value(metrics_df, "mAP50"), "Metrik evaluasi test")
    with stat4:
        render_info_card("mAP50-95", metric_value(metrics_df, "mAP50_95"), "Metrik evaluasi test")

    st.markdown('<div class="section-heading" style="margin-top:28px">Mulai Menggunakan Aplikasi</div>', unsafe_allow_html=True)
    action1, action2 = st.columns(2, gap="large")
    with action1:
        st.markdown(
            """
            <div class="step-card">
              <div class="step-title">1. Siapkan gambar</div>
              <div class="muted">Gunakan foto daun tomat dengan objek yang terlihat jelas dan pencahayaan yang cukup.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with action2:
        st.markdown(
            """
            <div class="step-card">
              <div class="step-title">2. Jalankan deteksi</div>
              <div class="muted">Buka menu <b>Deteksi Gambar</b>, unggah foto, lalu tekan tombol deteksi untuk melihat hasilnya.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if model is None:
        st.warning(
            f"Model belum dapat digunakan. {model_error or ''} "
            "Pastikan file bobot tersedia di `model/best.pt`."
        )


# ============================================================
# HALAMAN: TENTANG DATASET
# ============================================================
elif page == "Tentang Dataset":
    render_hero(
        "Tentang Dataset",
        "Informasi dataset yang digunakan sebagai dasar pelatihan model deteksi penyakit daun tomat.",
        "DATASET · PREPARATION",
    )

    st.markdown('<div class="section-heading">Ringkasan Dataset</div>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    with d1:
        render_info_card("Jumlah gambar awal", "1.001", "Jumlah pada deskripsi dataset")
    with d2:
        render_info_card("Format anotasi awal", "Pascal VOC", "Anotasi berbasis file XML")
    with d3:
        render_info_card("Ukuran gambar", "640 × 640", "Ukuran setelah preprocessing")

    st.markdown('<div class="section-heading" style="margin-top:28px">Pembagian Dataset</div>', unsafe_allow_html=True)
    st.write(
        "Dataset disusun ke dalam tiga subset, yaitu **train**, **valid**, dan **test**. "
        "Subset train digunakan untuk melatih model, validasi digunakan untuk memantau performa selama pelatihan, "
        "sedangkan test digunakan untuk evaluasi akhir."
    )
    st.markdown('<div class="section-heading" style="margin-top:24px">Preprocessing</div>', unsafe_allow_html=True)
    prep1, prep2 = st.columns(2, gap="large")
    with prep1:
        st.markdown(
            """
            <div class="step-card">
              <div class="step-title">Auto-orientation</div>
              <div class="muted">Orientasi gambar diseragamkan agar gambar dibaca dengan arah yang benar.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with prep2:
        st.markdown(
            """
            <div class="step-card">
              <div class="step-title">Resize 640 × 640</div>
              <div class="muted">Ukuran gambar disesuaikan menjadi 640 × 640 piksel sebelum digunakan dalam proses pelatihan.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.info(
        "Catatan: jumlah gambar dan rincian preprocessing di atas mengikuti informasi dataset yang digunakan. "
        "Jumlah file aktual pada setiap subset tidak dihitung ulang oleh halaman ini."
    )


# ============================================================
# HALAMAN: DETEKSI GAMBAR
# ============================================================
elif page == "Deteksi Gambar":
    render_hero(
        "Deteksi Penyakit Daun Tomat",
        "Unggah gambar daun tomat untuk memperoleh prediksi kelas penyakit, bounding box, dan confidence score.",
        "PREDICTION · IMAGE UPLOAD",
    )

    if model is None:
        st.error("Model YOLO belum tersedia atau gagal dimuat.")
        st.code("model/best.pt", language="text")
        if model_error:
            st.caption(f"Detail: {model_error}")
        st.stop()

    upload_col, guide_col = st.columns([1.1, 0.9], gap="large")
    with upload_col:
        st.markdown('<div class="section-heading">1. Unggah Gambar</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Pilih gambar daun tomat",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            help="Gunakan gambar yang jelas dan tidak terlalu buram agar hasil deteksi lebih baik.",
            key="tomato_image_upload",
        )
    with guide_col:
        st.markdown('<div class="section-heading">Petunjuk Penggunaan</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="content-card">
              <b>Format gambar</b><br><span class="muted">JPG, JPEG, atau PNG</span><br><br>
              <b>Confidence threshold</b><br><span class="muted">Atur batas confidence melalui sidebar.</span><br><br>
              <b>Hasil deteksi</b><br><span class="muted">Model menampilkan kelas, lokasi objek, dan confidence.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_signature = hashlib.md5(file_bytes).hexdigest()
        try:
            original_image = Image.open(BytesIO(file_bytes)).convert("RGB")
        except Exception:
            st.error("File tidak dapat dibaca sebagai gambar. Coba gunakan JPG atau PNG lain.")
            st.stop()

        prediction_signature = f"{file_signature}:{confidence_threshold:.2f}:{image_size}"
        if st.session_state.get("prediction_signature") != prediction_signature:
            st.session_state.pop("last_detection_result", None)
            st.session_state["prediction_signature"] = prediction_signature

        st.markdown('<div class="section-heading" style="margin-top:22px">Pratinjau Gambar</div>', unsafe_allow_html=True)
        preview_col, button_col = st.columns([1.1, 0.9], gap="large")
        with preview_col:
            st.image(original_image, caption=f"Gambar asli: {uploaded_file.name}", width="stretch")
        with button_col:
            st.markdown(
                f"""
                <div class="content-card" style="margin-bottom: 14px;">
                  <div class="credit-kicker" style="margin-bottom: 10px;">PARAMETER PREDIKSI SAAT INI</div>
                  <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                    <span class="muted">Confidence threshold</span>
                    <b>{confidence_threshold:.2f}</b>
                  </div>
                  <div style="display: flex; justify-content: space-between;">
                    <span class="muted">Image size</span>
                    <b>{image_size} px</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            detect_clicked = st.button(
                "🔍 Deteksi Penyakit Daun",
                type="primary",
                width="stretch",
            )
            if detect_clicked:
                with st.spinner("Model sedang menganalisis gambar..."):
                    try:
                        predictions = model.predict(
                            source=original_image,
                            conf=confidence_threshold,
                            imgsz=image_size,
                            verbose=False,
                        )
                        st.session_state["last_detection_result"] = predictions[0]
                        st.session_state["last_detection_filename"] = uploaded_file.name
                    except Exception as exc:
                        st.error(f"Prediksi gagal dijalankan: {exc}")
                        st.stop()

        result = st.session_state.get("last_detection_result")
        if result is not None:
            st.markdown('<div class="section-heading" style="margin-top:30px">2. Hasil Deteksi</div>', unsafe_allow_html=True)
            annotated_bgr = result.plot()
            annotated_image = Image.fromarray(annotated_bgr[:, :, ::-1])
            detection_df = build_detection_table(result, class_names)
            detection_count = len(detection_df)

            if detection_count > 0:
                top_class = detection_df["Kelas penyakit"].mode().iloc[0]
                top_confidence = max(float(value) for value in result.boxes.conf.detach().cpu().tolist())
                status_text = "Objek berhasil terdeteksi"
            else:
                top_class = "Tidak ada objek"
                top_confidence = 0.0
                status_text = "Tidak ditemukan deteksi pada threshold ini"

            inference_ms = float(result.speed.get("inference", 0.0))
            result_stat1, result_stat2, result_stat3 = st.columns(3)
            result_stat1.metric("Jumlah deteksi", detection_count)
            result_stat2.metric("Kelas dominan", top_class)
            result_stat3.metric("Confidence tertinggi", f"{top_confidence * 100:.2f}%")
            st.caption(f"{status_text} · Waktu inferensi: {inference_ms:.1f} ms")

            result_col, detail_col = st.columns([1.15, 0.85], gap="large")
            with result_col:
                st.image(annotated_image, caption="Gambar dengan bounding box", width="stretch")
                output_buffer = BytesIO()
                annotated_image.save(output_buffer, format="PNG")
                output_name = Path(st.session_state.get("last_detection_filename", uploaded_file.name)).stem
                st.download_button(
                    "⬇️ Download hasil deteksi",
                    data=output_buffer.getvalue(),
                    file_name=f"hasil_deteksi_{output_name}.png",
                    mime="image/png",
                    width="stretch",
                )
            with detail_col:
                st.markdown("**Detail objek terdeteksi**")
                if detection_count:
                    st.dataframe(detection_df, hide_index=True, width="stretch")
                    st.download_button(
                        "Download detail sebagai CSV",
                        data=make_csv_download(detection_df),
                        file_name=f"detail_deteksi_{output_name}.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                    st.markdown("**Jumlah deteksi per kelas**")
                    class_counts = (
                        detection_df["Kelas penyakit"]
                        .value_counts()
                        .rename_axis("Kelas")
                        .reset_index(name="Jumlah")
                    )
                    st.dataframe(class_counts, hide_index=True, width="stretch")
                else:
                    st.info(
                        "Belum ada objek yang terdeteksi. Coba gunakan gambar yang lebih jelas "
                        "atau turunkan confidence threshold pada sidebar."
                    )
            st.caption(
                f"Pengaturan prediksi: confidence ≥ {confidence_threshold:.2f} | image size: {image_size}. "
                "Confidence merupakan tingkat keyakinan model, bukan jaminan diagnosis."
            )
    else:
        st.info("Silakan unggah gambar daun tomat untuk memulai deteksi.")


# ============================================================
# HALAMAN: MODEL & EVALUASI
# ============================================================
else:
    render_hero(
        "Model & Evaluasi",
        "Informasi kelas yang dikenali model dan metrik evaluasi yang dihasilkan dari pengujian model.",
        "MODEL PERFORMANCE",
    )

    st.markdown('<div class="section-heading">Informasi Model</div>', unsafe_allow_html=True)
    info1, info2, info3 = st.columns(3)
    with info1:
        render_info_card("Algoritma", "YOLO", "Object Detection")
    with info2:
        render_info_card("Bobot model", "best.pt", "Bobot hasil training")
    with info3:
        render_info_card("Status", "Siap" if model is not None else "Tidak tersedia", "Status pemuatan model")

    if model_error:
        st.warning(f"Model belum tersedia atau gagal dimuat: {model_error}")

    st.markdown('<div class="section-heading" style="margin-top:28px">Kelas yang Dikenali Model</div>', unsafe_allow_html=True)
    if class_names:
        class_df = pd.DataFrame(
            [{"ID kelas": class_id, "Nama kelas": name} for class_id, name in class_names.items()]
        )
        st.dataframe(class_df, hide_index=True, width="stretch")
    else:
        st.info("Daftar kelas akan ditampilkan setelah model best.pt berhasil dimuat.")

    st.markdown('<div class="section-heading" style="margin-top:28px">Metrik Evaluasi Dataset Test</div>', unsafe_allow_html=True)
    if not metrics_df.empty:
        display_columns = [
            column for column in ["Precision", "Recall", "mAP50", "mAP50_95"]
            if column in metrics_df.columns
        ]
        if display_columns:
            st.dataframe(metrics_df[display_columns], hide_index=True, width="stretch")
            c1, c2, c3, c4 = st.columns(4)
            for container, column, label in zip(
                [c1, c2, c3, c4],
                ["Precision", "Recall", "mAP50", "mAP50_95"],
                ["Precision", "Recall", "mAP50", "mAP50-95"],
            ):
                with container:
                    render_info_card(label, metric_value(metrics_df, column), "Hasil evaluasi test")
        else:
            st.warning(
                "File summary_metrics.csv ditemukan, tetapi kolom Precision, Recall, mAP50, "
                "atau mAP50_95 tidak ditemukan. Periksa nama kolom pada file tersebut."
            )
    else:
        st.info(
            "Metrik evaluasi belum tersedia. Simpan hasil evaluasi test ke "
            "`model/summary_metrics.csv` untuk menampilkannya di halaman ini."
        )
    
    # ============================================================
    # VISUALISASI HASIL TRAINING DAN EVALUASI
    # ============================================================

    st.markdown(
        '<div class="section-heading" style="margin-top:32px">'
        'Visualisasi Hasil Evaluasi Model</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "Berikut merupakan visualisasi hasil pelatihan dan evaluasi "
        "model YOLO untuk mendeteksi penyakit daun tomat."
    )

    # 1. Confusion Matrix
    st.markdown(
        '<div class="section-heading" style="margin-top:24px">'
        'Confusion Matrix</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        image_path = EVALUATION_IMAGE_DIR / "confusion_matrix.png"

        if image_path.is_file():
            st.image(
                str(image_path),
                caption="Confusion Matrix",
                width="stretch",
            )
        else:
            st.warning("Gambar Confusion Matrix tidak ditemukan.")

    with col2:
        image_path = EVALUATION_IMAGE_DIR / "confusion_matrix_normalized.png"

        if image_path.is_file():
            st.image(
                str(image_path),
                caption="Normalized Confusion Matrix",
                width="stretch",
            )
        else:
            st.warning("Gambar Normalized Confusion Matrix tidak ditemukan.")

    # 2. Grafik Training
    st.markdown(
        '<div class="section-heading" style="margin-top:32px">'
        'Grafik Pelatihan Model</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "Grafik berikut menunjukkan perubahan nilai loss "
        "selama proses training dan perkembangan metrik validasi."
    )

    col3, col4 = st.columns(2, gap="large")

    with col3:
        image_path = EVALUATION_IMAGE_DIR / "training_loss_300dpi.png"

        if image_path.is_file():
            st.image(
                str(image_path),
                caption="YOLO Training Loss",
                width="stretch",
            )
        else:
            st.warning("Grafik Training Loss tidak ditemukan.")

    with col4:
        image_path = EVALUATION_IMAGE_DIR / "validation_metrics_300dpi.png"

        if image_path.is_file():
            st.image(
                str(image_path),
                caption="YOLO Validation Metrics",
                width="stretch",
            )
        else:
            st.warning("Grafik Validation Metrics tidak ditemukan.")



# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown(
    '<div class="small-note">TomatoCare · Aplikasi demonstrasi akademik Computer Vision. '
    'Hasil model bergantung pada kualitas dataset dan gambar masukan, sehingga tidak menggantikan pemeriksaan ahli tanaman.</div>',
    unsafe_allow_html=True,
)
