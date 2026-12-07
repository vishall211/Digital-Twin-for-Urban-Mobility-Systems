"""Re-benchmark Milestone 5 baselines on Milestone 7's chronological Curitiba split."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVR
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import network_eta as eta
OUT=HERE/'baselines'/'metrics_comparison.csv'
PRED=HERE/'baselines'/'test_predictions.parquet'
SEED=42

def main():
    train=pd.read_parquet(eta.DATA/'train.parquet')
    test=pd.read_parquet(eta.DATA/'test.parquet')
    # Same exact random held-out subset for every method; prevents compute-heavy SVR from
    # forcing different test populations. LightGBM is re-predicted on these same rows.
    test=test.sample(n=min(10000,len(test)),random_state=SEED).reset_index(drop=True)
    train_cap=min(200000,len(train))
    fit=train.sample(n=train_cap,random_state=SEED).reset_index(drop=True)
    med=float(fit.travel_time_sec.median())
    y=test.travel_time_sec.to_numpy(float)
    preds={}
    preds['Overall median baseline']=np.full(len(test),med)
    preds['Physics (18 km/h)']=np.clip(test.distance_m.to_numpy(float)/5,5,600)
    preds['Historical line/route/stop/time average']=eta.make_baseline(fit,test)
    preds['Last-hop persistence']=np.where(test.prev_travel_time_sec.to_numpy(float)>0,test.prev_travel_time_sec,fit.travel_time_sec.mean())
    # Production model: trained previously on all 1,867,759 prepared training rows.
    production=joblib.load(eta.MODELS/'network_lightgbm.joblib')
    production_meta=json.loads((eta.MODELS/'metadata.json').read_text())
    preds['Milestone 7 LightGBM (full prepared train)']=np.clip(
        production.predict(eta.feature_frame(test,production_meta['categories'])),0,600)
    production_train_rows=int(production_meta['train_rows'])
    # M5 numerical feature family, translated to M7's available fields (dwell is excluded).
    def features(df):
        x=pd.DataFrame(index=df.index)
        x['distance_m']=pd.to_numeric(df.distance_m,errors='coerce').fillna(0)
        x['prev_travel_time_sec']=pd.to_numeric(df.prev_travel_time_sec,errors='coerce').fillna(0)
        x['stop_order_in_trip']=pd.to_numeric(df.from_stop_seq,errors='coerce').fillna(0)
        b=pd.to_numeric(df.time_bin_5min,errors='coerce').fillna(0)
        x['sin_time_bin']=np.sin(2*np.pi*b/288); x['cos_time_bin']=np.cos(2*np.pi*b/288)
        x['is_peak_hour']=pd.to_numeric(df.is_peak_hour,errors='coerce').fillna(0)
        x['is_weekend']=pd.to_numeric(df.is_weekend,errors='coerce').fillna(0)
        return x.astype('float32')
    Xf=features(fit); Xt=features(test); yf=fit.travel_time_sec.to_numpy(float)
    scaler=StandardScaler(); Xfs=scaler.fit_transform(Xf); Xts=scaler.transform(Xt)
    models=[
      ('Linear Regression (Ridge)',Ridge(alpha=10,random_state=SEED),Xfs,Xts),
      ('SVM (RBF kernel approximation)',make_pipeline(Nystroem(kernel='rbf',gamma=1.0/Xf.shape[1],n_components=256,random_state=SEED),LinearSVR(C=10,epsilon=1,random_state=SEED,max_iter=3000)),Xfs,Xts),
      ('Neural Network (ANN)',MLPRegressor(hidden_layer_sizes=(64,32),max_iter=25,random_state=SEED,early_stopping=True),Xfs,Xts),
      ('Random Forest',RandomForestRegressor(n_estimators=30,max_depth=12,n_jobs=-1,random_state=SEED),Xf.to_numpy(),Xt.to_numpy()),
      ('Gradient Boosting (GBDT)',HistGradientBoostingRegressor(max_iter=80,max_depth=8,random_state=SEED),Xf.to_numpy(),Xt.to_numpy()),
    ]
    categories={c:sorted(fit[c].fillna('UNKNOWN').astype(str).unique().tolist())+['__UNKNOWN__'] for c in eta.CAT}
    lgbm=lgb.LGBMRegressor(objective='regression_l1',n_estimators=500,learning_rate=.04,
        num_leaves=31,max_depth=-1,min_child_samples=80,reg_lambda=2.,subsample=.8,
        subsample_freq=1,colsample_bytree=.85,random_state=SEED,n_jobs=4,verbosity=-1)
    t=time.time()
    lgbm.fit(eta.feature_frame(fit,categories),yf,categorical_feature='auto')
    preds['Milestone 7 LightGBM (matched volume)']=np.clip(lgbm.predict(eta.feature_frame(test,categories)),0,600)
    print(f'LightGBM: trained in {time.time()-t:.1f}s',flush=True)
    for name,est,xtr,xte in models:
        t=time.time(); target=yf
        est.fit(xtr,target); preds[name]=np.clip(est.predict(xte),0,600)
        print(f'{name}: trained in {time.time()-t:.1f}s',flush=True)
    # Kalman heuristic, identical update equations to Milestone 5.
    speeds=np.clip(fit.distance_m.to_numpy(float)/np.maximum(yf,1)*3.6,5,70)
    speed=float(np.median(speeds)); variance=15.; process=2.; meas=10.; kpred=[]
    for dist,prev in zip(test.distance_m.to_numpy(float),test.prev_travel_time_sec.to_numpy(float)):
        variance+=process
        if prev>0:
            obs=np.clip(dist/prev*3.6,5,70); gain=variance/(variance+meas)
            speed+=gain*(obs-speed); variance=(1-gain)*variance
        kpred.append(np.clip(dist/max(speed/3.6,1),5,600))
    preds['Kalman Filter Speed Tracker']=np.asarray(kpred)
    rows=[]
    for name,p in preds.items():
        rows.append({'method':name,'sample_count':len(y),'mae_sec':mean_absolute_error(y,p),
                     'rmse_sec':mean_squared_error(y,p)**.5,'r2':r2_score(y,p),
                     'train_rows': (production_train_rows if name == 'Milestone 7 LightGBM (full prepared train)' else (0 if name == 'Physics (18 km/h)' else train_cap)),
                     'test_sampling':'fixed 10,000 future test hops; train_rows records each method fit volume'})
    result=pd.DataFrame(rows).sort_values('mae_sec')
    result.to_csv(OUT,index=False)
    pd.DataFrame({'actual_sec':y,**{k:v for k,v in preds.items()}}).to_parquet(PRED,index=False)
    print(result[['method','sample_count','mae_sec','rmse_sec','r2']].to_string(index=False))
    print(f'Classical comparisons use {train_cap:,} shared training rows. Production LightGBM uses {production_train_rows:,} prepared rows. RBF SVM uses a 256-component Nystroem kernel approximation. Heuristic rows are not trained models.\nLSTM omitted: M5 used trip-packed, padded 3D sequences; M7 is a row-reservoir hop sample and does not retain trip sequences.')
if __name__=='__main__': main()
