import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='4'
import numpy as np,pandas as pd,lightgbm as lgb,gc,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent; O=ROOT/'eight';O.mkdir(exist_ok=True)
P=ROOT/'features_station_time_place.csv.gz'; start=pd.Timestamp('2025-12-01'); H=335*24
B=lambda d:(pd.Timestamp(d)-start).days*24
profile_end=B('2026-02-01'); train_end=B('2026-08-23'); val_end=B('2026-09-06')
d=pd.read_csv(P,usecols=['station_id','hour','rent','ret'],dtype={'station_id':'category','rent':'int32','ret':'int32'},parse_dates=['hour']);d=d[~d.station_id.isin(['ST0001','ST1220'])].copy();d.station_id=d.station_id.cat.remove_unused_categories();ids=d.station_id.cat.categories.to_numpy().astype(str);ss=d.station_id.cat.codes.to_numpy().astype('int32');hh=((d.hour-start)/pd.Timedelta(hours=1)).to_numpy().astype('int32');yy=d[['rent','ret']].to_numpy(dtype='int32');del d;gc.collect();assert len(np.unique(ss.astype('int64')*H+hh))==len(ss) and hh.min()>=0 and hh.max()<H and (yy>=0).all();dense=np.full((len(ids),H,2),np.nan,np.float32);dense[ss,hh]=yy
known=np.unique(ss[hh<profile_end]); eligible=np.isin(ss,known);tr=np.flatnonzero(eligible&(hh>=profile_end)&(hh<train_end));va=np.flatnonzero(eligible&(hh>=train_end)&(hh<val_end));te=np.flatnonzero(eligible&(hh>=val_end));assert len(np.unique(hh[te]//24))==56
rng=np.random.default_rng(42);nt_full=len(tr);tr=np.sort(rng.choice(tr, min(1000000,len(tr)),replace=False)); print('DATA',len(ss),len(ids),nt_full,len(tr),len(va),len(te),flush=True)
meta={'clean_rows':len(ss),'stations':len(ids),'eligible_train_rows':nt_full,'sample_train_rows':len(tr),'validation_rows':len(va),'evaluation_rows':len(te),'train_start':'2026-02-01','train_end':'2026-08-22','validation_start':'2026-08-23','validation_end':'2026-09-05','evaluation_start':'2026-09-06','evaluation_end':'2026-10-31','seed':42};(O/'metadata.json').write_text(json.dumps(meta,indent=2)); hist=dense[:,:profile_end];sm=np.nanmean(hist,axis=1);prof=np.nanmean(hist.reshape(len(ids),-1,24,2),axis=1);ts=pd.date_range(start,periods=H,freq='h');w=pd.read_csv(ROOT/'tashu_inputs/tashu_external_features.csv',parse_dates=['datetime']).set_index('datetime').reindex(ts);names=pd.read_csv(ROOT/'tashu7/prior/variable_selection_prior.csv').query('primary_no_spatial').feature.tolist()
# Original feature definitions, only past observations. No future rows used for training or calibration.
def build(ix):
 X=np.empty((len(ix),len(names)),np.float32,order='F')
 for i in range(0,len(ix),100000):
  sl=slice(i,i+100000); st=ss[ix[sl]];ht=hh[ix[sl]];dt=ts[ht];hod=ht%24;dow=dt.dayofweek.to_numpy();mon=dt.month.to_numpy();f={'weekend':dow>=5,'rush':(dow<5)&np.isin(hod,[7,8,9,17,18,19]),'hour_sin':np.sin(2*np.pi*hod/24),'hour_cos':np.cos(2*np.pi*hod/24),'hour':hod,'weekday':dow,'month':mon,'holiday':w.is_holiday_listed.to_numpy()[ht]}
  for j in [7,8,9,17,18,19]:f[f'hour_{j}']=hod==j
  for j,n in enumerate(['rent','ret']):f[n+'_station_mean']=sm[st,j];f[n+'_station_hour_mean']=np.where(np.isnan(prof[st,hod,j]),sm[st,j],prof[st,hod,j])
  def lag(k):return dense[st,ht-k]
  for k in [1,2,3,6,24,48,168]:
   z=lag(k);f[f'rent_lag{k}']=z[:,0];f[f'ret_lag{k}']=z[:,1]
  for c in ['temperature_c','precipitation_mm','wind_speed_ms','humidity_pct','precipitation_missing']:f['prev_'+c]=w[c].to_numpy()[ht-1]
  for k in [3,6,24]:
   z=np.stack([lag(j) for j in range(1,k+1)],axis=1);cnt=np.isfinite(z[:,:,0]).sum(1);su=np.nansum(z,axis=1,dtype=np.float64);me=np.divide(su,cnt[:,None],out=np.full_like(su,np.nan),where=cnt[:,None]>0);f[f'rent_rollmean{k}']=me[:,0];f[f'ret_rollmean{k}']=me[:,1];f[f'obs_count{k}']=cnt;f[f'net_rollsum{k}']=np.where(cnt>0,su[:,1]-su[:,0],np.nan);del z
  z=lag(1)-lag(4);f['rent_change_lag1_vs4']=z[:,0];f['ret_change_lag1_vs4']=z[:,1];rain=f['prev_precipitation_mm'];f['prev_rain_flag']=np.where(np.isnan(rain),np.nan,rain>0);f['prev_temperature_change']=f['prev_temperature_c']-w.temperature_c.to_numpy()[ht-2]; X[sl]=np.column_stack([f[n] for n in names])
 return X
xt=build(tr); xv=build(va); xe=build(te); del dense,hist;gc.collect();print('FEATURES ready',flush=True)
pars=dict(objective='regression',metric='rmse',learning_rate=.08,num_leaves=31,min_data_in_leaf=50,lambda_l1=0.,lambda_l2=1.,num_threads=4,seed=42,verbosity=-1,force_col_wise=True,feature_pre_filter=False)
vp=[];ep=[]; ds=lgb.Dataset(xt,label=yy[tr,0],feature_name=names,free_raw_data=False);ds.construct()
for j,target in enumerate([yy[tr,0],yy[tr,1],yy[tr,1]-yy[tr,0]]):
 ds.set_label(target);m=lgb.train(pars,ds,num_boost_round=240);m.save_model(str(O/f'model_{j}.txt'));vp.append(m.predict(xv,num_threads=4));ep.append(m.predict(xe,num_threads=4));print('FIT',j,flush=True)
rows=[]; snaps=[]
for label,ix,ps in [('validation',va,vp),('evaluation',te,ep)]:
 pair=np.maximum(np.column_stack(ps[:2]),0); direct=ps[2]; net=yy[ix,1]-yy[ix,0];ind=pair[:,1]-pair[:,0];total=pair.sum(1);snaps.append((label,ix,pair,direct,ind,total))
 for weight in [0,.25,.5,.75,1]:
  pred=(1-weight)*ind+weight*direct;v=np.maximum(total,np.abs(pred));rp=np.column_stack(((v-pred)/2,(v+pred)/2));rows.append({'period':label,'weight':weight,'n':len(net),'net_RMSE':np.sqrt(np.mean((net-pred)**2)),'rent_RMSE':np.sqrt(np.mean((yy[ix,0]-rp[:,0])**2)),'return_RMSE':np.sqrt(np.mean((yy[ix,1]-rp[:,1])**2))})
r=pd.DataFrame(rows);weight=r[r.period=='validation'].sort_values(['net_RMSE','weight']).iloc[0].weight;r.to_csv(O/'metrics.csv',index=False);meta['selected_weight']=float(weight);(O/'metadata.json').write_text(json.dumps(meta,indent=2));print(r.to_string(index=False),'SELECTED',weight,flush=True)
for label,ix,pair,direct,ind,total in snaps:
 pred=(1-weight)*ind+weight*direct;v=np.maximum(total,np.abs(pred));rp=np.column_stack(((v-pred)/2,(v+pred)/2));np.savez_compressed(O/f'{label}_pred.npz',ids=ids,station=ss[ix],hour=hh[ix],actual=yy[ix],selected=rp)
