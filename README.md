# UAS Praktikum Machine Learning 2026/2027

Soal yang di amabil adalah BAGIAN I: KLASIFIKASI DENGAN DEEP LEARNING (LSTM). Kami melakukan klasifikasi detak jantung (ECG) dengan **LSTM**, ekstraksi fitur **PCA**, penanganan imbalanced **SMOTE** dan **Random Under-Sampling (RUS)**.

## Dataset

ECG Heartbeat Categorization Dataset (MIT-BIH Arrhythmia): https://www.kaggle.com/datasets/shayanfazeli/heartbeat

## Skenario

| Skenario               | Alur                                                  |
| ---------------------- | ----------------------------------------------------- |
| 1 Baseline             | Cek Missing Value → MinMaxScaler → LSTM               |
| 2 Ekstraksi fitur      | Cek Missing Value → MinMaxScaler → PCA → LSTM         |
| 3 Imbalanced 1         | Cek Missing Value → MinMaxScaler → SMOTE → LSTM       |
| 4 Imbalanced 2         | Cek Missing Value → MinMaxScaler → RUS → LSTM         |
| 5 Fitur + Imbalanced 1 | Cek Missing Value → MinMaxScaler → PCA → SMOTE → LSTM |
| 6 Fitur + Imbalanced 2 | Cek Missing Value → MinMaxScaler → PCA → RUS → LSTM   |

Scaler, PCA, dan resampling hanya di-fit pada data training (data testing tidak pernah di-resample).
Metrik: akurasi, presisi, recall, F1 (macro), ROC-AUC one-vs-rest, waktu training & testing.

## Cara menjalankan

1. Buka `UAS_LSTM_ECG.ipynb` di Google Colab (Runtime GPU).
   Jika RAM/waktu terbatas, isi `SAMPLE_SIZE` (mis. 40000).
2. Jalankan semua sel. Hasil: tabel `artifacts/hasil_skenario.csv` dan model terbaik di `artifacts/`.
3. Di Colab, `artifacts.zip` terunduh otomatis. Ekstrak isinya ke folder `artifacts/` di repo ini, lalu:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
