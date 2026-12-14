# 🌾 Prediksi Produksi Padi Kab/Kota Jawa Barat
Random Forest & XGBoost Regressor + aplikasi Streamlit.

## Struktur
- `train.py` – training, tuning, evaluasi, simpan model & gambar laporan
- `app.py` – aplikasi Streamlit
- `data/` – dataset (CSV), `model/` – model terlatih (`.joblib`) + `meta.json`
- `requirements.txt`

## Jalankan lokal
```bash
pip install -r requirements.txt
python train.py        # opsional, model sudah disertakan
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Buat repository **public** baru di GitHub, mis. `prediksi-padi-jabar`.
2. Upload semua isi folder ini (termasuk `data/` dan `model/`).
3. Buka https://share.streamlit.io → login dengan GitHub → **Create app**.
4. Pilih repository, branch `main`, Main file path `app.py`. Klik **Deploy**.
5. Tunggu build ±2–5 menit. URL: `https://<nama-app>.streamlit.app`.
