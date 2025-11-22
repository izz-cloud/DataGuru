import streamlit as st
import pandas as pd
import joblib
import os
import sys
import matplotlib.pyplot as plt

# ============================
#   PATH & IMPORT SETUP
# ============================
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from src.controller.preprocessing import clean_text
    from src.controller.predict import predict_sentiment
except ModuleNotFoundError as e:
    st.error(f"Modul tidak ditemukan: {e}")
    st.stop()

# ============================
#   PAGE CONFIG
# ============================
st.set_page_config(
    page_title="Analisis Sentimen SMK",
    layout="wide",
)

# ============================
#   CACHED MODEL LOADER
# ============================
@st.cache_resource
def load_model_cache():
    model = joblib.load('src/model/sentiment_model.joblib')
    vectorizer = joblib.load('src/model/tfidf_vectorizer.joblib')
    return model, vectorizer


# ============================
#   MAIN APP
# ============================
def main():

    # ------ HEADER ------
    st.markdown("""
    <div style="text-align:center; padding: 10px">
        <h1 style="margin-bottom:0;">📊 Analisis Sentimen SMK</h1>
        <p style="font-size:17px; color:#777">Data Science • Machine Learning • NLP</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Load model
    try:
        model, vectorizer = load_model_cache()
    except FileNotFoundError:
        st.error("Model belum tersedia")
        return

    # ------ INPUT SECTION ------
    st.subheader("📝 Input Manual atau Upload CSV")
    st.markdown(
        "<p style='color:#777;'>Masukkan komentar atau unggah file untuk analisis massal.</p>",
        unsafe_allow_html=True,
    )

    input_box = st.container()
    with input_box:
        col_input1, col_input2 = st.columns([2, 1])

        with col_input1:
            st.markdown("#### ✏️ Input Manual")
            input_text = st.text_area(
                "Komentar:",
                height=150,
                placeholder="Tulis komentar di sini...",
            )

        with col_input2:
            st.markdown("#### 📂 Upload CSV")
            uploaded_file = st.file_uploader("Unggah File (CSV)", type=['csv'])

    st.markdown("")
    tombol_analytics = st.button("🚀 Jalankan Analisis", use_container_width=True)

    # Layout untuk hasil
    chart_col, table_col = st.columns([2, 1])

    # =======================
    # ANALISIS BARU DIMULAI
    # =======================
    if tombol_analytics:

        # ---------------------------------------
        # 1. ANALISIS FILE CSV
        # ---------------------------------------
        if uploaded_file is not None:
            try:
                sample = uploaded_file.read().decode('utf-8-sig')
                delimiter = ';' if sample.count(';') > sample.count(',') else ','
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, sep=delimiter, encoding='utf-8-sig', on_bad_lines='skip')
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")
                return

            if 'Komentar' not in df.columns:
                st.error("File CSV harus memiliki kolom 'Komentar'.")
                return

            df = df[df['Komentar'].notna()]
            if df.empty:
                st.error("Tidak ada komentar valid dalam file CSV.")
                return

            # Preprocessing & predicting
            df['clean_text'] = df['Komentar'].apply(clean_text)
            df['Sentimen'], df['Persentase'] = zip(*df['Komentar'].apply(
                lambda x: predict_sentiment(str(x), model, vectorizer)
            ))

            # ---------- CHART ----------
            with chart_col:
                st.subheader("📊 Visualisasi Sentimen")

                sentiment_counts = df['Sentimen'].value_counts()

                if sentiment_counts.empty:
                    st.error("Tidak ada data untuk divisualisasikan.")
                else:
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

                    # Bar Chart
                    bars = ax1.bar(
                        sentiment_counts.index,
                        [0] * len(sentiment_counts),
                        color=['#66b3ff', '#ff9999'],
                        width=0.6
                    )
                    ax1.set_ylim(0, sentiment_counts.max() * 1.2)
                    ax1.set_ylabel("Jumlah Komentar")
                    ax1.set_xlabel("Kategori Sentimen")
                    ax1.grid(axis='y', linestyle='--', alpha=0.6)
                    ax1.spines['top'].set_visible(False)
                    ax1.spines['right'].set_visible(False)

                    # Bar Value Label
                    for bar, val in zip(bars, sentiment_counts.values):
                        bar.set_height(val)
                        ax1.text(
                            bar.get_x() + bar.get_width() / 2,
                            val + (sentiment_counts.max() * 0.05),
                            f"{int(val)}",
                            ha='center', va='bottom'
                        )

                    # Pie Chart
                    ax2.pie(
                        sentiment_counts.values,
                        labels=sentiment_counts.index,
                        autopct='%1.1f%%',
                        colors=['#66b3ff', '#ff9999'],
                        startangle=90,
                        wedgeprops={'edgecolor': 'white'}
                    )

                    plt.tight_layout()
                    st.pyplot(fig)

            # ---------- TABLE ----------
            with table_col:
                st.subheader("📄 Laporan Data")
                st.dataframe(df[['Komentar', 'Sentimen', 'Persentase']], use_container_width=True)

        # ---------------------------------------
        # 2. ANALISIS MANUAL
        # ---------------------------------------
        elif input_text.strip():
            sentiment, confidence = predict_sentiment(input_text, model, vectorizer)
            cleaned = clean_text(input_text)

            with chart_col:
                st.subheader("🔍 Hasil Analisis Sentimen")
                st.markdown(
                    f"""
                    <div style="padding:15px; border-radius:10px; background:#0a0a0a;">
                        <h3>Hasil: <b>{sentiment.upper()}</b></h3>
                        <p>Tingkat keyakinan: <b>{confidence:.2f}%</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with table_col:
                st.subheader("🧾 Detail Data")
                st.write(f"**Teks Asli:** {input_text}")
                st.write(f"**Setelah Preprocessing:** {cleaned}")

        # ---------------------------------------
        # NO INPUT
        # ---------------------------------------
        else:
            st.error("Tidak ada teks atau file yang di-upload!")


# ============================
#   RUN APP
# ============================
if __name__ == "__main__":
    main()
