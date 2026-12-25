import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parent; inp=p.parent/'tashu_inputs'
a=np.memmap(p/'raw.bin',dtype='int32',mode='r').reshape(-1,4); oldids=np.array((p/'ids.txt').read_text().splitlines()); ids=np.array(sorted(set(oldids)-{'ST0001','ST1220'})); code=pd.Index(ids).get_indexer(oldids); H=335*24; valid=code[a[:,0]]>=0; s=code[a[valid,0]]; h=a[valid,1]; y=a[valid,2:]; keys=s*H+h; assert np.unique(keys).size==len(keys) and (y>=0).all(); dense=np.full((len(ids),H,2),np.nan,np.float32);dense[s,h]=y; start=pd.Timestamp('2025-12-01'); b=[(pd.Timestamp(x)-start).days*24 for x in ['2026-02-01','2026-10-04','2026-10-18']]; known=np.unique(s[h<b[0]]); eligible=np.isin(s,known); ix=np.flatnonzero(eligible&(h>=b[0])); ix=ix[np.argsort(keys[ix])]; ss=s[ix];hh=h[ix]; yy=y[ix]; del a,s,h,y,keys,ix,eligible,valid
hist=dense[:,:b[0]]; sm=np.nanmean(hist,axis=1); prof=np.nanmean(hist.reshape(len(ids),-1,24,2),axis=1); ts=pd.date_range(start,periods=H,freq='h'); w=pd.read_csv(inp/'tashu_external_features.csv',parse_dates=['datetime']).set_index('datetime').reindex(ts); names=pd.read_csv(p/'prior/variable_selection_prior.csv').query('primary_no_spatial').feature.tolist(); np.savez(p/'index.npz',station=ss,hour=hh,actual=yy,ids=ids,names=names); X=np.lib.format.open_memmap(p/'X.npy',mode='w+',dtype='float32',shape=(len(ss),len(names)),fortran_order=True)
for i in range(0,len(ss),200000):
 sl=slice(i,i+200000); st=ss[sl]; ht=hh[sl]; dt=ts[ht]; hod=ht%24; dow=dt.dayofweek.to_numpy(); mon=dt.month.to_numpy(); f={'weekend':dow>=5,'rush':(dow<5)&np.isin(hod,[7,8,9,17,18,19]),'hour_sin':np.sin(2*np.pi*hod/24),'hour_cos':np.cos(2*np.pi*hod/24),'hour':hod,'weekday':dow,'month':mon,'holiday':w.is_holiday_listed.to_numpy()[ht]}
 for j in [7,8,9,17,18,19]:f[f'hour_{j}']=hod==j
 for j,n in enumerate(['rent','ret']): f[n+'_station_mean']=sm[st,j]; f[n+'_station_hour_mean']=np.where(np.isnan(prof[st,hod,j]),sm[st,j],prof[st,hod,j])
 def lag(k):return dense[st,ht-k]
 for k in [1,2,3,6,24,48,168]:
  z=lag(k);f[f'rent_lag{k}']=z[:,0];f[f'ret_lag{k}']=z[:,1]
 for c in ['temperature_c','precipitation_mm','wind_speed_ms','humidity_pct','precipitation_missing']:f['prev_'+c]=w[c].to_numpy()[ht-1]
 for k in [3,6,24]:
  z=np.stack([lag(j) for j in range(1,k+1)],axis=1); cnt=np.isfinite(z[:,:,0]).sum(1); su=np.nansum(z,axis=1,dtype=np.float64); me=np.divide(su,cnt[:,None],out=np.full_like(su,np.nan),where=cnt[:,None]>0); f[f'rent_rollmean{k}']=me[:,0];f[f'ret_rollmean{k}']=me[:,1];f[f'obs_count{k}']=cnt;f[f'net_rollsum{k}']=np.where(cnt>0,su[:,1]-su[:,0],np.nan);del z
 z=lag(1)-lag(4); f['rent_change_lag1_vs4']=z[:,0];f['ret_change_lag1_vs4']=z[:,1];rain=f['prev_precipitation_mm'];f['prev_rain_flag']=np.where(np.isnan(rain),np.nan,rain>0);f['prev_temperature_change']=f['prev_temperature_c']-w.temperature_c.to_numpy()[ht-2]; X[sl]=np.column_stack([f[n] for n in names]);
 if i%1000000==0: print(i,len(ss),flush=True)
X.flush();print('done',X.shape,flush=True)
