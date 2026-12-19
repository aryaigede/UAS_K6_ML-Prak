"""Aplikasi Streamlit - Klasifikasi Detak Jantung (ECG) dengan LSTM terbaik dari 6 skenario.
Jalankan:  streamlit run app.py
Butuh folder artifacts/ hasil menjalankan notebook (best_lstm.keras, scaler.pkl, meta.json, [pca.pkl]).
"""
import json, os, time
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")  # backend tanpa GUI, aman dipakai di thread Streamlit
import matplotlib.pyplot as plt

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
st.set_page_config(page_title="Klasifikasi ECG - LSTM", layout="wide")


@st.cache_resource
def load_artifacts():
    from tensorflow import keras
    meta = json.load(open(os.path.join(ART, "meta.json")))
    model = keras.models.load_model(os.path.join(ART, "best_lstm.keras"))
    scaler = joblib.load(os.path.join(ART, "scaler.pkl"))
    pca = joblib.load(os.path.join(ART, "pca.pkl")) if meta["use_pca"] else None
    return meta, model, scaler, pca


def predict(X, model, scaler, pca):
    Z = scaler.transform(X)
    if pca is not None:
        Z = pca.transform(Z)
    Z = Z.reshape(Z.shape[0], Z.shape[1], 1).astype("float32")
    t0 = time.perf_counter()
    proba = model.predict(Z, verbose=0)
    return proba, time.perf_counter() - t0


st.title("Klasifikasi Detak Jantung (ECG) dengan LSTM")
st.caption("UAS Praktikum Machine Learning - Bagian I | Dataset MIT-BIH (Kaggle: shayanfazeli/heartbeat)")

if not os.path.exists(os.path.join(ART, "meta.json")):
    st.error("Folder artifacts/ belum ada. Jalankan notebook sampai bagian 8 terlebih dahulu.")
    st.stop()

meta, model, scaler, pca = load_artifacts()
CLASSES = meta["class_names"]
N_IN = meta["n_input"]

with st.sidebar:
    st.subheader("Identitas Kelompok")
    st.markdown("""
**Kelompok 6 — Kelas TI-C8**
- I Gede Arya Saputra (`434241127`)
- Ryan Ermaulid Apriansyah (`434241129`)
- Roisatul Ummah (`434241130`)
""")
    st.divider()
    st.header("Model terpakai")
    st.write(f"**{meta['best_scenario']}**")
    st.write(f"Ekstraksi fitur: {'PCA' if meta['use_pca'] else 'tidak'}")
    st.write(f"Imbalanced: {meta['imbalanced']}")
    st.write("Hyperparameter:", meta["params"])
    st.subheader("Metrik data test")
    for k, v in meta["metrics"].items():
        st.metric(k, f"{v:.4f}")

tab1, tab2, tab3 = st.tabs(["Prediksi", "Perbandingan 6 skenario", "Tentang"])

with tab1:
    src = st.radio("Sumber data", ["Contoh dari data test", "Upload CSV"], horizontal=True)
    df = None
    if src == "Contoh dari data test":
        p = os.path.join(ART, "sample_beats.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
        else:
            st.warning("sample_beats.csv tidak ditemukan.")
    else:
        st.write(f"Format: tiap baris = {N_IN} nilai sinyal (boleh ditambah kolom `label` di akhir), dengan atau tanpa header.")
        up = st.file_uploader("Upload CSV", type="csv")
        if up is not None:
            raw = pd.read_csv(up, header=None)
            if pd.to_numeric(raw.iloc[0], errors="coerce").isna().any():
                raw = raw.iloc[1:].reset_index(drop=True)  # baris pertama adalah header
            raw = raw.apply(pd.to_numeric, errors="coerce")
            if raw.shape[1] == N_IN + 1:
                raw.columns = [f"t{i}" for i in range(N_IN)] + ["label"]
            elif raw.shape[1] == N_IN:
                raw.columns = [f"t{i}" for i in range(N_IN)]
            else:
                st.error(f"Jumlah kolom {raw.shape[1]}, seharusnya {N_IN} atau {N_IN + 1}.")
                raw = None
            df = raw

    if df is not None and len(df):
        feats = [f"t{i}" for i in range(N_IN)]
        X = df[feats].values.astype("float32")
        if np.isnan(X).any():
            st.warning("Ada missing value; diisi 0 (nilai padding pada dataset).")
            X = np.nan_to_num(X)
        proba, dt = predict(X, model, scaler, pca)
        pred = proba.argmax(1)

        out = pd.DataFrame({"prediksi": [CLASSES[i] for i in pred],
                            "keyakinan": proba.max(1).round(4)})
        if "label" in df.columns:
            out.insert(0, "aktual", [CLASSES[int(i)] for i in df["label"]])
            acc = (pred == df["label"].astype(int).values).mean()
            st.success(f"Akurasi pada {len(df)} sinyal ini: {acc:.2%}")
        st.caption(f"Waktu prediksi {len(df)} sinyal: {dt * 1000:.1f} ms")

        i = st.selectbox("Pilih sinyal untuk dilihat", range(len(df)),
                         format_func=lambda k: f"#{k} - prediksi {CLASSES[pred[k]]}")
        c1, c2 = st.columns([2, 1])
        with c1:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(X[i], linewidth=1.5)
            ax.set_xlabel("Sampel (125 Hz)")
            ax.set_ylabel("Amplitudo")
            ax.set_title(f"Sinyal ECG #{i} — Prediksi: {CLASSES[pred[i]]}")
            ax.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            st.write("Probabilitas per kelas")
            st.bar_chart(pd.DataFrame({"probabilitas": proba[i]}, index=[c.split()[0] for c in CLASSES]))
        st.dataframe(out, use_container_width=True)
        st.download_button("Unduh hasil prediksi (CSV)", out.to_csv(index=False), "prediksi.csv")

        with st.expander("Penjelasan Singkat Kelas Detak Jantung (N, S, V, F, Q)"):
            st.markdown("""
- **N (Normal):** Detak jantung normal dan teratur.
- **S (Supraventricular):** Detak tambahan/tidak teratur yang berasal dari bilik atas jantung (serambi).
- **V (Ventricular):** Detak tambahan/tidak teratur yang berasal dari bilik bawah jantung (ventrikel).
- **F (Fusion):** Detak gabungan antara detak normal dan detak tidak normal yang terjadi bersamaan.
- **Q (Unknown / Paced):** Detak yang tidak dapat dikategorikan ke kelas lain atau berasal dari alat pacu jantung.
""")

with tab2:
    p = os.path.join(ART, "hasil_skenario.csv")
    if os.path.exists(p):
        res = pd.read_csv(p, index_col=0)
        st.subheader("Tabel Perbandingan 6 Skenario")
        st.dataframe(res, use_container_width=True)
        st.subheader("Perbandingan Metrik Evaluasi")
        st.bar_chart(res[["Akurasi", "Recall (macro)", "F1 (macro)", "AUC (OvR macro)"]])
        st.subheader("Perbandingan Waktu Komputasi")
        st.bar_chart(res[["Waktu training (s)", "Waktu testing (s)"]])
    else:
        st.info("hasil_skenario.csv belum ada.")

with tab3:
    st.subheader("Identitas Kelompok")
    st.markdown("""
**Kelompok 6 — Kelas TI-C8**
- I Gede Arya Saputra (`434241127`)
- Ryan Ermaulid Apriansyah (`434241129`)
- Roisatul Ummah (`434241130`)
""")
    st.subheader("Penjelasan Kelas Detak Jantung (AAMI EC57)")
    st.markdown("""
Model ini mengelompokkan sinyal detak jantung (ECG) ke dalam 5 kategori utama:
- **N (Normal):** Detak jantung normal dan sehat dengan irama teratur.
- **S (Supraventricular ectopic):** Detak jantung prematur/tambahan yang muncul lebih awal dari bilik atas jantung (atrium/serambi).
- **V (Ventricular ectopic):** Detak jantung prematur/tambahan yang berasal dari bilik bawah jantung (ventrikel), biasanya terlihat lebih lebar pada grafik ECG.
- **F (Fusion):** Detak gabungan yang terjadi ketika sinyal detak normal dan detak ventrikel muncul pada waktu yang hampir bersamaan.
- **Q (Unknown / Paced):** Detak yang bentuknya tidak teridentifikasi ke dalam empat kelas di atas, atau detak yang dihasilkan oleh alat pacu jantung (*pacemaker*).
""")
    st.subheader("Alur Pemrosesan")
    st.markdown("""
Cek missing value → MinMaxScaler → (PCA) → (SMOTE / RUS, hanya data train) → LSTM → evaluasi.

*Catatan: Aplikasi ini dibuat untuk keperluan tugas akademik, bukan sebagai alat diagnosis medis.*
""")
