import base64
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "paket_model_diabetes.joblib"
paket = joblib.load(MODEL_PATH)

st.set_page_config(
    page_title="DbScan - Diabetes Scanner",
    page_icon= Path("assets/Gemini_Generated_Image_5max5v5max5v5max.png"),
    layout="wide",
)


def load_css():
  css_file = Path("assets/style.css")
  if css_file.exists():
    st.markdown(
        f"<style>{css_file.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


def get_logo_base64():
  logo_path = Path("assets/Gemini_Generated_Image_5max5v5max5v5max.png")
  if logo_path.exists():
    return base64.b64encode(logo_path.read_bytes()).decode("utf-8")
  return None


load_css()


@st.cache_resource
def muat_paket_model():
  path = Path("models/paket_model_diabetes.joblib")
  return joblib.load(path)


try:
  paket = muat_paket_model()
  model = paket["model"]
  scaler = paket["scaler"]
  use_scaler = paket["use_scaler"]
  medians = paket["medians"]
  feature_columns = paket["feature_columns"]
  model_name = paket["model_name"]
except Exception as e:
  st.error(
      "Gagal memuat model. Pastikan file models/paket_model_diabetes.joblib"
      f" sudah ada. Error: {e}"
  )
  st.stop()

# 1. Navbar dengan Logo DbScan
logo_b64 = get_logo_base64()
if logo_b64:
  logo_html = (
      f'<img src="data:image/png;base64,{logo_b64}" class="brand-logo"'
      ' alt="DbScan Logo">'
  )
else:
  logo_html = '<span style="font-size: 1.7rem;">🩺</span>'

st.markdown(
    f"""
    <div class="navbar-custom">
        <div class="brand-wrapper">
            {logo_html}
            <div class="brand-text">Db<span>Scan</span></div>
        </div>
        <div class="nav-badge">
            Proyek Machine Learning • Pertemuan 14
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Hero Section
st.markdown(
    f"""
    <div class="hero-container">
        <div class="hero-badge">Diabetes Scanner</div>
        <div class="hero-title">Empowering Health<br>Through Machine Learning</div>
        <div class="hero-subtitle">
            Estimasi risiko diabetes secara instan berbasis parameter numerik klinis menggunakan
            model terbaik hasil eksperimen (<b>{model_name}</b>).
        </div>
        <a href="#mulai-prediksi" class="hero-btn">Mulai Cek Risiko ↓</a>
    </div>
    """,
    unsafe_allow_html=True,
)

# 3. Accent Strip
st.markdown(
    """
    <div class="accent-strip">
        <div class="accent-item">🔬 8 Parameter Klinis</div>
        <div class="accent-item">•</div>
        <div class="accent-item">⚙️ Imputasi Median Tanpa Leakage</div>
        <div class="accent-item">•</div>
        <div class="accent-item">📊 Rekayasa Fitur BMI &amp; Usia</div>
        <div class="accent-item">•</div>
        <div class="accent-item">🛡️ Deteksi Risiko Dini</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 4. Ringkasan Metrik Utama
m1, m2, m3, m4 = st.columns(4)
with m1:
  st.markdown(
      f'<div class="metric-card"><div class="metric-label">Model'
      f' Aktif</div><div class="metric-value">{model_name}</div></div>',
      unsafe_allow_html=True,
  )
with m2:
  st.markdown(
      '<div class="metric-card"><div class="metric-label">Jumlah'
      ' Data</div><div class="metric-value">768 Baris</div></div>',
      unsafe_allow_html=True,
  )
with m3:
  st.markdown(
      '<div class="metric-card"><div class="metric-label">Fitur'
      ' Dasar</div><div class="metric-value">8 Indikator</div></div>',
      unsafe_allow_html=True,
  )
with m4:
  st.markdown(
      '<div class="metric-card"><div class="metric-label">Fitur'
      ' Rekayasa</div><div class="metric-value">BMI_Category &amp;'
      ' Age_Group</div></div>',
      unsafe_allow_html=True,
  )

st.write("")
st.markdown(
    """
    <div class="edu-note">
        <b>Catatan Edukasi:</b> Hasil prediksi ini merupakan bagian dari proyek pembelajaran Machine Learning dan <b>bukan diagnosis medis</b>. Konsultasikan dengan tenaga kesehatan profesional untuk pemeriksaan klinis.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div id="mulai-prediksi"></div>', unsafe_allow_html=True)

tab_prediksi, tab_info = st.tabs(
    ["🔍 Prediksi Risiko", "📊 Info Data & Alur Model"]
)

with tab_prediksi:
  with st.form("form_prediksi_diabetes"):
    st.subheader("1. Parameter Klinis & Laboratorium")
    c1, c2, c3 = st.columns(3)

    with c1:
      st.caption("Riwayat & Profil Dasar")
      pregnancies = st.number_input(
          "Pregnancies (Jumlah Kehamilan)",
          min_value=0,
          max_value=20,
          value=2,
          help="Jumlah kehamilan yang pernah dialami.",
      )
      age = st.number_input(
          "Age (Usia - Tahun)",
          min_value=1,
          max_value=120,
          value=33,
          help="Usia responden dalam tahun.",
      )
      dpf = st.number_input(
          "Diabetes Pedigree Function",
          min_value=0.0,
          max_value=3.0,
          value=0.470,
          step=0.01,
          format="%.3f",
          help="Fungsi silsilah/riwayat keluarga terkait diabetes.",
      )

    with c2:
      st.caption("Kadar Glukosa & Insulin")
      glucose = st.number_input(
          "Glucose (Kadar Glukosa Plasma)",
          min_value=0,
          max_value=250,
          value=120,
          help="Konsentrasi glukosa plasma (mg/dL). Nilai 0 akan diisi median.",
      )
      insulin = st.number_input(
          "Insulin (Kadar Insulin Serum 2 Jam)",
          min_value=0,
          max_value=900,
          value=80,
          help="Insulin serum 2 jam (mu U/mL). Nilai 0 akan diisi median.",
      )

    with c3:
      st.caption("Tekanan Darah & Antropometri")
      blood_pressure = st.number_input(
          "Blood Pressure (Tekanan Darah Diastolik)",
          min_value=0,
          max_value=150,
          value=72,
          help="Tekanan darah diastolik (mm Hg). Nilai 0 akan diisi median.",
      )
      skin_thickness = st.number_input(
          "Skin Thickness (Ketebalan Lipatan Kulit)",
          min_value=0,
          max_value=120,
          value=29,
          help=(
              "Ketebalan lipatan kulit trisep (mm). Nilai 0 akan diisi median."
          ),
      )
      bmi = st.number_input(
          "BMI (Body Mass Index)",
          min_value=0.0,
          max_value=80.0,
          value=32.0,
          step=0.1,
          help="Indeks massa tubuh (berat dalam kg / tinggi dalam m²).",
      )

    submit = st.form_submit_button(
        "Jalankan Prediksi", type="primary", use_container_width=True
    )

  if submit:
    df_input = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }])

    kolom_nol = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]
    nilai_diimputasi = []
    for col in kolom_nol:
      if df_input.loc[0, col] == 0 and col in medians:
        df_input.loc[0, col] = medians[col]
        nilai_diimputasi.append(f"{col} -> {medians[col]:.1f}")

    bmi_val = float(df_input.loc[0, "BMI"])
    if bmi_val < 18.5:
      bmi_cat = 0
      label_bmi = "Underweight (< 18.5)"
    elif bmi_val < 25.0:
      bmi_cat = 1
      label_bmi = "Normal (18.5 - 24.9)"
    elif bmi_val < 30.0:
      bmi_cat = 2
      label_bmi = "Overweight (25.0 - 29.9)"
    else:
      bmi_cat = 3
      label_bmi = "Obese (>= 30.0)"

    age_val = int(df_input.loc[0, "Age"])
    if age_val < 30:
      age_group = 0
      label_age = "< 30 Tahun"
    elif age_val < 50:
      age_group = 1
      label_age = "30 - 49 Tahun"
    else:
      age_group = 2
      label_age = ">= 50 Tahun"

    df_input["BMI_Category"] = bmi_cat
    df_input["Age_Group"] = age_group
    df_input = df_input[feature_columns]

    X_final = scaler.transform(df_input) if use_scaler else df_input
    pred = int(model.predict(X_final)[0])
    prob_diabetes = float(model.predict_proba(X_final)[0][1]) * 100

    st.divider()
    st.subheader("2. Hasil Analisis Prediksi")

    res_left, res_right = st.columns([1.3, 1])

    with res_left:
      if pred == 1:
        st.markdown(
            f"""
            <div class="result-card result-high">
                <div class="result-badge-high">⚠️ Terindikasi Risiko Diabetes (Kelas 1)</div>
                <div class="result-prob">Probabilitas Terprediksi Diabetes: <b>{prob_diabetes:.2f}%</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
      else:
        st.markdown(
            f"""
            <div class="result-card result-low">
                <div class="result-badge-low">✅ Risiko Rendah / Tidak Terindikasi Diabetes (Kelas 0)</div>
                <div class="result-prob">Probabilitas Terprediksi Diabetes: <b>{prob_diabetes:.2f}%</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

      st.progress(min(max(prob_diabetes / 100.0, 0.0), 1.0))

      if nilai_diimputasi:
        st.caption(
            "Nilai `0` otomatis diganti median data latih pada fitur: "
            + ", ".join(nilai_diimputasi)
        )

    with res_right:
      st.markdown("**Fitur Turunan Otomatis**")
      st.write(f"- **BMI_Category:** `{bmi_cat}` ({label_bmi})")
      st.write(f"- **Age_Group:** `{age_group}` ({label_age})")
      st.write(
          f"- **StandardScaler Dipakai:** `{'Ya' if use_scaler else 'Tidak'}`"
      )

    with st.expander("Lihat Tabel Fitur Final yang Masuk ke Model"):
      st.dataframe(df_input, use_container_width=True)

with tab_info:
  st.subheader("Ringkasan Dataset & Preprocessing")
  st.write(
      "Dataset terdiri dari **768 baris** dan **9 kolom** (8 fitur input + 1"
      " target `Outcome`). Nilai nol pada fitur medis tertentu ditangani"
      " menggunakan nilai median dari *training set* (tanpa *data leakage*),"
      " lalu ditambahkan fitur kategorikal `BMI_Category` dan `Age_Group`."
  )

  fitur_info = pd.DataFrame([
      {
          "Fitur": "Pregnancies",
          "Tipe": "Numerik",
          "Keterangan": "Jumlah kehamilan",
      },
      {
          "Fitur": "Glucose",
          "Tipe": "Numerik",
          "Keterangan": "Kadar glukosa plasma (0 -> median)",
      },
      {
          "Fitur": "BloodPressure",
          "Tipe": "Numerik",
          "Keterangan": "Tekanan darah diastolik (0 -> median)",
      },
      {
          "Fitur": "SkinThickness",
          "Tipe": "Numerik",
          "Keterangan": "Ketebalan lipatan kulit (0 -> median)",
      },
      {
          "Fitur": "Insulin",
          "Tipe": "Numerik",
          "Keterangan": "Kadar insulin serum 2 jam (0 -> median)",
      },
      {
          "Fitur": "BMI",
          "Tipe": "Numerik",
          "Keterangan": "Indeks massa tubuh (0 -> median)",
      },
      {
          "Fitur": "DiabetesPedigreeFunction",
          "Tipe": "Numerik",
          "Keterangan": "Skor riwayat keluarga diabetes",
      },
      {"Fitur": "Age", "Tipe": "Numerik", "Keterangan": "Usia dalam tahun"},
      {
          "Fitur": "BMI_Category",
          "Tipe": "Turunan",
          "Keterangan": "0: Underweight, 1: Normal, 2: Overweight, 3: Obese",
      },
      {
          "Fitur": "Age_Group",
          "Tipe": "Turunan",
          "Keterangan": "0: <30 thn, 1: 30-49 thn, 2: >=50 thn",
      },
  ])
  st.dataframe(fitur_info, use_container_width=True, hide_index=True)

# 5. Footer
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    """
    <div style="
        background-color: #304B8E;
        color: #F0EFE0;
        border-radius: 20px;
        padding: 1.6rem 2rem;
        border: 1px solid #4688BD;
        margin-top: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1.5rem;
        flex-wrap: wrap;
    ">
        <div style="max-width: 520px;">
            <div style="font-size: 1.35rem; font-weight: 800; color: #FFFFFF; margin-bottom: 0.35rem;">
                Db<span style="color: #83D7EA;">Scan</span>
            </div>
            <div style="font-size: 0.9rem; color: #F0EFE0; margin-bottom: 0.35rem; font-weight: 600;">
                Diabetes Scanner • Mini Project Machine Learning
            </div>
            <div style="font-size: 0.82rem; color: #F0EFE0; line-height: 1.55;">
                Website sederhana untuk membantu mengenali estimasi risiko diabetes berdasarkan beberapa indikator kesehatan. Hasil yang ditampilkan hanya berupa prediksi dan bukan diagnosis medis.
            </div>
        </div>
        <div style="font-size: 1.30rem; color: #83D7EA; margin-bottom: 0.35rem; font-weight: 800;">
            <div style="color: #FFFFFF; font-weight: 800;">Muhammad Revolvere Rey Autarchy</div>
            <div>202343500166</div>
            <div style="font-size: 0.9rem; color: #F0EFE0; margin-top: 0.25rem; font-weight: 500;">© 2026 DbScan Project</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
