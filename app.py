import json
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
import joblib, numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st

st.set_page_config(page_title="Prediksi Produksi Padi Jawa Barat", page_icon="🌾", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/produksi_bersih.csv")

@st.cache_resource
def load_models():
    """Melatih RF & XGBoost dari data saat aplikasi pertama dibuka (cepat, beberapa detik)."""
    p = load_meta()["best_params"]
    d = pd.read_csv("data/produksi_bersih.csv").sort_values(["kode_kabupaten_kota", "tahun"])
    g = d.groupby("kode_kabupaten_kota").produksi_padi
    d["lag1"], d["lag2"] = g.shift(1), g.shift(2)
    d["is_kota"] = d.nama_kabupaten_kota.str.startswith("KOTA").astype(int)
    d = d.dropna(subset=["lag1", "lag2"])
    X = pd.DataFrame({"log_lag1": np.log1p(d.lag1), "growth_lag1": np.log1p(d.lag1) - np.log1p(d.lag2),
                      "is_kota": d.is_kota, "kode_kabupaten_kota": d.kode_kabupaten_kota})
    y = np.log1p(d.produksi_padi) - np.log1p(d.lag1)
    rf = RandomForestRegressor(random_state=42, n_jobs=-1, **p["Random Forest"]).fit(X, y)
    xgb = XGBRegressor(random_state=42, **p["XGBoost"]).fit(X, y)
    return {"Random Forest": rf, "XGBoost": xgb}

@st.cache_data
def load_meta():
    return json.load(open("model/meta.json"))

df, models, meta = load_data(), load_models(), load_meta()

def features(lag1, lag2, kode, is_kota):
    return pd.DataFrame({"log_lag1": [np.log1p(lag1)], "growth_lag1": [np.log1p(lag1) - np.log1p(lag2)],
                         "is_kota": [is_kota], "kode_kabupaten_kota": [kode]})

def predict_next(model_name, lag1, lag2, kode, is_kota):
    X = features(lag1, lag2, kode, is_kota)
    if model_name == "Rata-rata RF + XGBoost":
        g = np.mean([m.predict(X)[0] for m in models.values()])
    else:
        g = models[model_name].predict(X)[0]
    return float(np.expm1(np.log1p(lag1) + g))

def forecast(model_name, kode, is_kota, lag1, lag2, years):
    out = []
    for _ in range(years):
        p = predict_next(model_name, lag1, lag2, kode, is_kota)
        out.append(p); lag2, lag1 = lag1, p
    return out

LAST = int(df.tahun.max())
st.title("🌾 Prediksi Produksi Padi Kabupaten/Kota di Jawa Barat")
st.caption("Random Forest & XGBoost Regressor · Data BPS/Open Data Jabar 2013–2022")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediksi", "🗺️ Semua Kab/Kota", "📊 Evaluasi Model", "ℹ️ Tentang"])

with st.sidebar:
    st.header("Pengaturan")
    names = sorted(df.nama_kabupaten_kota.unique())
    kab = st.selectbox("Kabupaten/Kota", names, index=names.index("KABUPATEN INDRAMAYU"))
    horizon = st.slider("Tahun prediksi", LAST + 1, LAST + 3, LAST + 1)
    model_name = st.radio("Model", ["Random Forest", "XGBoost", "Rata-rata RF + XGBoost"])
    st.caption("Prediksi >1 tahun ke depan dilakukan bertahap (hasil tahun sebelumnya dipakai sebagai input), sehingga error bisa menumpuk.")

hist = df[df.nama_kabupaten_kota == kab].sort_values("tahun")
kode = int(hist.kode_kabupaten_kota.iloc[0]); is_kota = int(kab.startswith("KOTA"))
v1, v2 = float(hist.produksi_padi.iloc[-1]), float(hist.produksi_padi.iloc[-2])

with tab1:
    st.subheader(kab.title())
    c1, c2 = st.columns(2)
    manual = st.toggle("Ubah input secara manual (skenario what-if)")
    if manual:
        v1 = c1.number_input(f"Produksi {LAST} (ton)", 0.0, 5e6, v1, step=1000.0)
        v2 = c2.number_input(f"Produksi {LAST-1} (ton)", 0.0, 5e6, v2, step=1000.0)
    else:
        c1.metric(f"Produksi {LAST} (aktual)", f"{v1:,.0f} ton")
        c2.metric(f"Produksi {LAST-1} (aktual)", f"{v2:,.0f} ton")
    preds = forecast(model_name, kode, is_kota, v1, v2, horizon - LAST)
    target = preds[-1]
    st.metric(f"Prediksi produksi {horizon}", f"{target:,.0f} ton", f"{(target / v1 - 1) * 100:+.1f}% vs {LAST}" if v1 > 0 else None)
    fig = go.Figure()
    fig.add_scatter(x=hist.tahun, y=hist.produksi_padi, mode="lines+markers", name="Aktual", line_color="#2e7d32")
    fig.add_scatter(x=[LAST] + list(range(LAST + 1, horizon + 1)), y=[hist.produksi_padi.iloc[-1]] + preds,
                    mode="lines+markers", name="Prediksi", line=dict(color="#e65100", dash="dash"))
    fig.update_layout(height=380, yaxis_title="Ton", xaxis=dict(dtick=1), margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    st.warning("Produksi banyak kab/kota turun tajam pada 2021 (kemungkinan terkait perubahan data/kondisi), sehingga prediksi sebaiknya dipakai sebagai gambaran tren, bukan angka pasti.")

with tab2:
    rows = []
    for n, g in df.groupby("nama_kabupaten_kota"):
        g = g.sort_values("tahun"); a, b = float(g.produksi_padi.iloc[-1]), float(g.produksi_padi.iloc[-2])
        k, ik = int(g.kode_kabupaten_kota.iloc[0]), int(n.startswith("KOTA"))
        rows.append({"Kabupaten/Kota": n.title(), f"Aktual {LAST}": a, f"Prediksi {LAST+1}": predict_next(model_name, a, b, k, ik)})
    t = pd.DataFrame(rows); t["Perubahan (%)"] = ((t.iloc[:, 2] / t.iloc[:, 1] - 1) * 100).round(1)
    t = t.sort_values(f"Prediksi {LAST+1}", ascending=False).reset_index(drop=True)
    st.metric(f"Total Jawa Barat {LAST+1} (prediksi)", f"{t.iloc[:, 2].sum():,.0f} ton", f"{(t.iloc[:, 2].sum() / t.iloc[:, 1].sum() - 1) * 100:+.1f}% vs {LAST}")
    st.dataframe(t.style.format({t.columns[1]: "{:,.0f}", t.columns[2]: "{:,.0f}"}), width="stretch", height=560)
    st.download_button("⬇️ Unduh CSV", t.to_csv(index=False), f"prediksi_padi_{LAST+1}.csv", "text/csv")

with tab3:
    st.markdown(f"**Skema uji:** latih pada target 2015–2020 ({meta['n_train']} baris), uji pada 2021–2022 ({meta['n_test']} baris). Baseline = produksi tahun sebelumnya.")
    ev = pd.DataFrame(meta["holdout"]).T.rename(columns={"MAE": "MAE (ton)", "RMSE": "RMSE (ton)"})
    st.dataframe(ev.style.format({"MAE (ton)": "{:,.0f}", "RMSE (ton)": "{:,.0f}", "R2": "{:.3f}", "MAPE": "{:.1f}%"}), width="stretch")
    st.info("Pada data uji (yang memuat penurunan tajam 2021), baseline sederhana masih sulit dikalahkan. Ini temuan jujur: data hanya 27 wilayah × 10 tahun.")
    imp = pd.DataFrame(meta["importance"]).rename(index={"log_lag1": "Produksi tahun lalu (log)", "growth_lag1": "Pertumbuhan tahun lalu", "is_kota": "Berstatus kota", "kode_kabupaten_kota": "Kode wilayah"})
    st.bar_chart(imp)

with tab4:
    st.markdown(f"""
**Cara kerja:** model memprediksi *laju pertumbuhan* produksi padi dari fitur: produksi tahun lalu, pertumbuhan tahun lalu, status kota/kabupaten, dan kode wilayah. Hasilnya diubah kembali menjadi ton.

**Hyperparameter terbaik:** RF `{meta['best_params']['Random Forest']}` · XGBoost `{meta['best_params']['XGBoost']}`

**Sumber data:** Open Data Jawa Barat (produksi padi per kab/kota 2013–2022). Data produksi ladang (2013–2020) dan produktivitas (2015–2020) dipakai untuk analisis eksplorasi karena tidak mencakup tahun terbaru.

**Catatan:** Kab. Pangandaran tahun 2013 bernilai 0 dan dianggap data kosong. Aplikasi ini untuk keperluan tugas akademik.
""")
