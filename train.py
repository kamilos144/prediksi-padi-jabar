"""Training: Prediksi Produksi Padi Kab/Kota Jawa Barat (Random Forest & XGBoost)."""
import json, itertools, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os; os.makedirs("report/figs",exist_ok=True)

# ---------- 1. Data ----------
d = pd.read_csv("data/produksi_padi.csv")[["kode_kabupaten_kota","nama_kabupaten_kota","tahun","produksi_padi"]]
# Kab. Pangandaran (pemekaran 2012) bernilai 0 pada 2013 -> dianggap data kosong
d.loc[(d.nama_kabupaten_kota=="KABUPATEN PANGANDARAN")&(d.tahun==2013),"produksi_padi"] = np.nan
d = d.sort_values(["kode_kabupaten_kota","tahun"]).reset_index(drop=True)
d.to_csv("data/produksi_bersih.csv",index=False)

FEATURES = ["log_lag1","growth_lag1","is_kota","kode_kabupaten_kota"]
def make_features(lag1, lag2, kode, is_kota):
    return pd.DataFrame({"log_lag1":np.log1p(lag1),"growth_lag1":np.log1p(lag1)-np.log1p(lag2),
                         "is_kota":is_kota,"kode_kabupaten_kota":kode})
g = d.groupby("kode_kabupaten_kota").produksi_padi
d["lag1"], d["lag2"] = g.shift(1), g.shift(2)
d["is_kota"] = d.nama_kabupaten_kota.str.startswith("KOTA").astype(int)
m = d.dropna(subset=["lag1","lag2"]).copy()
X = make_features(m.lag1, m.lag2, m.kode_kabupaten_kota, m.is_kota)
m["target"] = np.log1p(m.produksi_padi) - np.log1p(m.lag1)   # log growth
def back(df, pred): return np.expm1(np.log1p(df.lag1) + pred)

def metrics(y,p):
    return dict(MAE=float(mean_absolute_error(y,p)), RMSE=float(mean_squared_error(y,p)**.5),
                R2=float(r2_score(y,p)), MAPE=float(np.mean(np.abs(p-y)/np.maximum(y,1))*100))

def build(name, **hp):
    if name=="Random Forest": return RandomForestRegressor(random_state=42, n_jobs=-1, **hp)
    return XGBRegressor(random_state=42, **hp)

GRID = {"Random Forest": dict(n_estimators=[200,400], max_depth=[4,6,8], min_samples_leaf=[2,4]),
        "XGBoost": dict(n_estimators=[150,300], max_depth=[2,3,4], learning_rate=[0.03,0.1])}

# ---------- 2. Tuning (rolling-origin CV pada tahun target 2018-2020) ----------
def cv_mae(name, hp):
    s=[]
    for ty in (2018,2019,2020):
        tr, va = m[m.tahun<ty], m[m.tahun==ty]
        mdl = build(name, **hp).fit(X.loc[tr.index], tr.target)
        s.append(mean_absolute_error(va.produksi_padi, back(va, mdl.predict(X.loc[va.index]))))
    return np.mean(s)
best={}; tuning=[]
for name,grid in GRID.items():
    rows=[]
    for vals in itertools.product(*grid.values()):
        hp=dict(zip(grid.keys(),vals)); rows.append((cv_mae(name,hp),hp))
    rows.sort(key=lambda r:r[0]); best[name]=rows[0][1]
    tuning.append(dict(model=name,best_params=rows[0][1],cv_mae=float(rows[0][0])))
    print(name, rows[0])

# ---------- 3. Evaluasi hold-out (latih 2015-2020, uji 2021-2022) ----------
tr, te = m[m.tahun<=2020], m[m.tahun>=2021]
results={"Baseline (naive: tahun lalu)": metrics(te.produksi_padi, te.lag1)}
preds={"Aktual":te.produksi_padi.values,"Baseline":te.lag1.values}
for name in GRID:
    mdl = build(name, **best[name]).fit(X.loc[tr.index], tr.target)
    p = back(te, mdl.predict(X.loc[te.index])); preds[name]=p.values
    results[name]=metrics(te.produksi_padi,p)
# per tahun uji
per_year={}
for ty in (2021,2022):
    sub=te[te.tahun==ty]; per_year[ty]={"Baseline":metrics(sub.produksi_padi,sub.lag1)}
    for name in GRID:
        mdl = build(name, **best[name]).fit(X.loc[m[m.tahun<ty].index], m[m.tahun<ty].target)
        per_year[ty][name]=metrics(sub.produksi_padi, back(sub, mdl.predict(X.loc[sub.index])))
print(pd.DataFrame(results).T.round(2)); 

# ---------- 4. Model final (semua data s.d. 2022) ----------
final={}
for name in GRID:
    final[name]=build(name, **best[name]).fit(X, m.target)
    joblib.dump(final[name], f"model/{name.split()[0].lower()}.joblib")
imp = {n:dict(zip(FEATURES, map(float, final[n].feature_importances_))) for n in final}

# ---------- 5. Gambar untuk laporan ----------
plt.rcParams.update({"figure.dpi":130,"axes.spines.top":False,"axes.spines.right":False})
tot=d.groupby("tahun").produksi_padi.sum()/1e6
fig,ax=plt.subplots(figsize=(7,3.5)); ax.plot(tot.index,tot.values,marker="o",color="#2e7d32"); ax.set_title("Total produksi padi Jawa Barat"); ax.set_ylabel("Juta ton"); ax.set_xticks(tot.index); fig.tight_layout(); fig.savefig("report/figs/total.png"); plt.close()
last=d[d.tahun==2022].nlargest(10,"produksi_padi")
fig,ax=plt.subplots(figsize=(7,4)); ax.barh(last.nama_kabupaten_kota.str.title()[::-1],last.produksi_padi[::-1]/1e3,color="#558b2f"); ax.set_title("10 produsen padi terbesar (2022)"); ax.set_xlabel("Ribu ton"); fig.tight_layout(); fig.savefig("report/figs/top10.png"); plt.close()
fig,ax=plt.subplots(figsize=(6,3.2)); 
for n in final: ax.barh([f"{n}:{k}" for k in FEATURES],[imp[n][k] for k in FEATURES])
ax.set_title("Feature importance"); fig.tight_layout(); fig.savefig("report/figs/importance.png"); plt.close()
fig,axs=plt.subplots(1,2,figsize=(9,4),sharex=True,sharey=True)
for ax,n in zip(axs,GRID):
    ax.scatter(preds["Aktual"]/1e3,preds[n]/1e3,s=14,alpha=.7); mx=preds["Aktual"].max()/1e3; ax.plot([0,mx],[0,mx],"r--"); ax.set_title(n); ax.set_xlabel("Aktual (ribu ton)")
axs[0].set_ylabel("Prediksi (ribu ton)"); fig.tight_layout(); fig.savefig("report/figs/aktual_vs_pred.png"); plt.close()

# ---------- 6. Simpan metadata ----------
lad=pd.read_csv("data/produksi_padi_ladang.csv"); prd=pd.read_csv("data/produktivitas_padi.csv")
mm=d.merge(lad[["kode_kabupaten_kota","tahun","produksi_padi_ladang"]],on=["kode_kabupaten_kota","tahun"]).merge(prd[["kode_kabupaten_kota","tahun","produktivitas_padi2"]],on=["kode_kabupaten_kota","tahun"])
corr=mm[["produksi_padi","produksi_padi_ladang","produktivitas_padi2"]].corr().round(3).to_dict()
meta=dict(features=FEATURES,best_params=best,tuning=tuning,holdout=results,per_year={str(k):v for k,v in per_year.items()},
          importance=imp,n_train=int(len(tr)),n_test=int(len(te)),n_all=int(len(m)),corr=corr,
          best_model=min(("Random Forest","XGBoost"),key=lambda n:results[n]["MAE"]))
json.dump(meta,open("model/meta.json","w"),indent=1,default=str)
pd.DataFrame(preds).assign(kab=te.nama_kabupaten_kota.values,tahun=te.tahun.values).to_csv("report/prediksi_holdout.csv",index=False)
print(json.dumps({k:meta[k] for k in ["best_params","best_model","importance"]},indent=1))
print(per_year)
