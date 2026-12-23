import base64
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import sklearn.compose._column_transformer as _ct

from ml_pipeline import DepressionStudentFeatureEngineer, IQRClipper  # noqa: F401

BASE = Path(__file__).resolve().parent
ASSETS = BASE / "assets"
MODEL_PATH = BASE / "models" / "model_depresi_student_best.joblib"
SLEEP = ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"]

from PIL import Image
st.set_page_config(page_title="MindX", page_icon=Image.open(ASSETS / "Logo.png"), layout="wide")

def html(text):
    st.markdown(text, unsafe_allow_html=True)


# Patch kompatibilitas beda versi scikit-learn
if not hasattr(_ct, "_RemainderColsList"):
    _ct._RemainderColsList = type("_RemainderColsList", (list,), {})


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    art = joblib.load(MODEL_PATH)
    prep = art["pipeline"].named_steps.get("prep")
    for _, trans, _ in getattr(prep, "transformers_", []):
        for _, step in getattr(trans, "steps", []):
            if type(step).__name__ == "SimpleImputer" and not hasattr(step, "_fill_dtype"):
                step._fill_dtype = step.statistics_.dtype
    return art


artifact = load_artifact()
model_name = artifact.get("model_name", "Mode Pratinjau") if artifact else "Mode Pratinjau"

if (ASSETS / "style.css").exists():
    html(f"<style>{(ASSETS / 'style.css').read_text(encoding='utf-8')}</style>")

logo = ASSETS / "Logo.png"
logo_html = (f'<img src="data:image/png;base64,{base64.b64encode(logo.read_bytes()).decode()}" '
             'alt="MINDX Logo" class="mc-logo-img" />') if logo.exists() else "🧠"

# Navbar
html(f"""
<div class="mc-nav">
  <div class="mc-brand">
    {logo_html}
    <span class="mc-wordmark">
      <span class="mc-word-primary">Mind</span><span class="mc-word-accent">X</span>
    </span>
  </div>
  <div class="mc-nav-pill">Proyek Machine Learning • Pertemuan 14</div>
</div>
""")

# Hero
html(f"""
<div class="mc-hero">
  <div class="mc-badge">DEPRESSION SCANNER</div>
  <h1>Understanding Mental Health Through Machine Learning</h1>
  <p>
    Estimasi awal risiko depresi secara instan berdasarkan indikator akademik,
    pola tidur, beban finansial, dan dukungan sosial menggunakan model terbaik
    hasil eksperimen (<strong>{model_name}</strong>).
  </p>
  <a class="mc-cta" href="#mulai-skrining">Mulai Cek Risiko ↓</a>
</div>
""")

# Feature strip
html("""
<div class="mc-strip">
  📋 10 Parameter Mahasiswa • ⚙️ Imputasi & IQR Clipping Tanpa Leakage •
  📊 Rekayasa Fitur Stres & Rasio Tidur • 🛡️ Deteksi Risiko Dini
</div>
""")

# Kartu statistik
stats = [
    ("MODEL AKTIF", model_name),
    ("DATASET", "Depression Student"),
    ("FITUR DASAR", "10 Indikator"),
    ("FITUR REKAYASA", "Stres, Rasio Tidur & Flag"),
]
for col, (label, value) in zip(st.columns(4), stats):
    with col:
        html(f'<div class="mc-stat-card"><div class="mc-stat-label">{label}</div>'
             f'<div class="mc-stat-value">{value}</div></div>')

# Catatan edukasi
html("""
<div class="mc-note">
  <strong>Catatan Edukasi:</strong> Hasil prediksi ini merupakan bagian dari proyek
  pembelajaran Machine Learning dan <strong>bukan diagnosis medis</strong>.
  Konsultasikan dengan psikolog atau tenaga kesehatan profesional
  untuk pemeriksaan klinis.
</div>
""")

html('<div id="mulai-skrining"></div>')

tab_pred, tab_info = st.tabs(["🔍 Prediksi Risiko", "📊 Info Data & Alur Model"])

with tab_pred:
    st.subheader("1. Parameter Mahasiswa & Kebiasaan Harian")
    left, right = st.columns([1.2, 0.9], gap="large")

    with left, st.form("form_prediksi_depresi"):
        ya_tidak = {"No": "Tidak", "Yes": "Ya"}
        jenis_kelamin = {"Male": "Laki-laki", "Female": "Perempuan"}
        durasi_tidur = {
            "Less than 5 hours": "Kurang dari 5 jam",
            "5-6 hours": "5–6 jam",
            "7-8 hours": "7–8 jam",
            "More than 8 hours": "Lebih dari 8 jam",
        }
        pola_makan = {
            "Healthy": "Sehat",
            "Moderate": "Cukup",
            "Unhealthy": "Tidak sehat",
        }

        st.markdown("**Profil & Indikator Dasar**")
        a, b = st.columns(2)
        gender = a.selectbox(
            "Jenis Kelamin",
            ["Male", "Female"],
            format_func=jenis_kelamin.get,
        )
        age = b.number_input("Usia (Tahun)", 17, 45, 21)

        st.markdown("**Akademik & Beban Finansial**")
        a, b, c = st.columns(3)
        pressure = a.slider("Tekanan Akademik (1–5)", 1, 5, 3)
        satisfaction = b.slider("Kepuasan Kuliah (1–5)", 1, 5, 3)
        financial = c.slider("Beban Finansial (1–5)", 1, 5, 3)

        st.markdown("**Gaya Hidup & Faktor Risiko**")
        a, b = st.columns(2)
        sleep = a.selectbox(
            "Durasi Tidur Harian",
            SLEEP,
            index=2,
            format_func=durasi_tidur.get,
        )
        hours = a.number_input("Jam Belajar / Tugas per Hari", 0.0, 16.0, 6.0, 0.5)
        diet = b.selectbox(
            "Pola Makan",
            ["Healthy", "Moderate", "Unhealthy"],
            index=1,
            format_func=pola_makan.get,
        )
        family = b.selectbox(
            "Riwayat Gangguan Mental di Keluarga",
            ["No", "Yes"],
            format_func=ya_tidak.get,
        )
        suicidal = st.selectbox(
            "Pernah Memiliki Pikiran Menyakiti Diri / Putus Asa?",
            ["No", "Yes"],
            format_func=ya_tidak.get,
        )
        run = st.form_submit_button("Jalankan Prediksi", use_container_width=True)
    with right:
        st.markdown("### Hasil Estimasi")
        if run and suicidal == "Yes":
            st.error("Kamu tidak harus menghadapinya sendirian. Hubungi 119 ext. 8 atau healing119.id, "
                     "atau ceritakan ke orang yang kamu percaya. Jika dalam bahaya, segera ke IGD.")
        if not run:
            st.info("Lengkapi semua parameter, lalu klik **Jalankan Prediksi**.")
        elif artifact is None:
            st.warning("File model tidak ditemukan, prediksi belum bisa dijalankan.")
        else:
            input_row = {
                "Gender": gender,
                "Age": age,
                "Academic Pressure": pressure,
                "Study Satisfaction": satisfaction,
                "Sleep Duration": sleep,
                "Dietary Habits": diet,
                "Have you ever had suicidal thoughts ?": suicidal,
                "Study Hours": hours,
                "Financial Stress": financial,
                "Family History of Mental Illness": family,
            }
            row = pd.DataFrame([input_row])
            for col in artifact.get("feature_columns", row.columns):
                if col not in row:
                    row[col] = None
            row = row[artifact.get("feature_columns", list(row.columns))]
            prob = float(artifact["pipeline"].predict_proba(row)[0, 1])

            level, label = (("low", "Rendah") if prob < 0.35 else
                            ("mid", "Sedang") if prob < 0.65 else ("high", "Tinggi"))
            html(f'<span class="mc-pill-{level}">Risiko {label}</span>')
            st.metric("Probabilitas Risiko Depresi", f"{prob:.1%}")
            st.progress(prob)
            st.caption(f"Model: {model_name}")

            st.markdown("**Catatan Indikator:**")
            checks = [(pressure >= 4, "Tekanan akademik berada di level tinggi (4–5)."),
                      (financial >= 4, "Beban finansial berada di level tinggi (4–5)."),
                      (sleep in SLEEP[:2], "Durasi tidur di bawah rekomendasi 7–8 jam."),
                      (suicidal == "Yes", "Terdeteksi indikator sensitif — segera hubungi layanan konseling.")]
            notes = [text for hit, text in checks if hit]
            for note in notes or ["Sebagian besar indikator terpantau dalam batas wajar."]:
                st.write(f"• {note}")

with tab_info:
    st.subheader("Ringkasan Dataset & Preprocessing")
    st.write("Dataset terdiri dari **10 fitur input dasar** mahasiswa dan target risiko depresi. "
             "Nilai kosong atau outlier numerik ditangani di dalam pipeline menggunakan imputasi "
             "dan `IQRClipper` (tanpa *data leakage*), lalu ditambahkan fitur turunan "
             "`fe_sleep_hours`, `fe_total_stress`, rasio akademik, dan indikator risiko.")
    features = """Gender|Kategorikal|Jenis kelamin mahasiswa (Male / Female)
Age|Numerik|Usia mahasiswa dalam tahun
Academic Pressure|Numerik (1–5)|Tingkat tekanan akademik (1 = rendah, 5 = tinggi)
Study Satisfaction|Numerik (1–5)|Tingkat kepuasan terhadap perkuliahan
Sleep Duration|Kategorikal|Kategori durasi tidur harian
Dietary Habits|Kategorikal|Pola makan (Healthy / Moderate / Unhealthy)
Have you ever had suicidal thoughts ?|Kategorikal|Indikator pikiran menyakiti diri / putus asa (No / Yes)
Study Hours|Numerik|Rata-rata jam belajar atau tugas per hari
Financial Stress|Numerik (1–5)|Tingkat beban finansial mahasiswa
Family History of Mental Illness|Kategorikal|Riwayat gangguan mental di keluarga (No / Yes)
fe_sleep_hours|Turunan|Estimasi jam tidur numerik dari kategori Sleep Duration
fe_total_stress|Turunan|Gabungan skor tekanan akademik dan finansial"""
    st.dataframe(pd.DataFrame([r.split("|") for r in features.splitlines()],
                              columns=["Fitur", "Tipe", "Keterangan"]),
                 use_container_width=True, hide_index=True)
    st.markdown("### Alur Pipeline & Evaluasi")
    st.write("1. **Feature Engineering (`DepressionStudentFeatureEngineer`)** — membentuk fitur turunan "
             "tanpa menyentuh label target.\n"
             "2. **Preprocessing (`ColumnTransformer`)** — imputasi median/modus, `IQRClipper`, "
             "`RobustScaler`, dan `OneHotEncoder`.\n"
             "3. **Training & Seleksi** — perbandingan model dengan `StratifiedKFold` dan pemilihan "
             "model terbaik (**SVM (RBF)** di artifact aktif).")
    image = ASSETS / "evaluasi_depresi_student.png"
    if image.exists():
        st.image(str(image), caption="Evaluasi Model: ROC, Precision-Recall, dan Confusion Matrix",
                 use_container_width=True)

# Footer
html("""
<div class="mc-footer">
  <div class="mc-footer-left">
    <div class="mc-footer-brand">
      <span class="mc-footer-brand-main">Mind</span><span class="mc-footer-brand-accent">X</span>
    </div>
    <div class="mc-footer-title">Depression Scanner • Mini Project Machine Learning</div>
    <div class="mc-footer-sub">
      Website ini merupakan platform skrining awal berbasis machine learning untuk membantu mengenali estimasi 
      risiko depresi berdasarkan sejumlah indikator kehidupan sehari-hari. Hasil prediksi bukan diagnosis medis 
      dan tidak menggantikan konsultasi dengan tenaga profesional.
    </div>
  </div>
  <div class="mc-footer-right">
    <div class="mc-footer-author">Muhammad Revolvere Rey Autarchy</div>
    <div class="mc-footer-nim">202343500166</div>
    <div class="mc-footer-copy">© 2026 MINDX Project</div>
  </div>
</div>
""")
