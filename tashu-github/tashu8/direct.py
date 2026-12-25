import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb,gc,time
p=Path(__file__).resolve().parent; o=p/'results'; prev=p.parent/'tashu7';z=np.load(prev/'index.npz'); h=z['hour'];y=z['actual'];s=z['station'];ids=z['ids'];names=z['names'].tolist();X=np.load(prev/'X.npy',mmap_mode='r');start=pd.Timestamp('2025-12-01');B=lambda d:(pd.Timestamp(d)-start).days*24
tr=np.flatnonzero(h<B('2026-10-04'));va=np.flatnonzero((h>=B('2026-10-04'))&(h<B('2026-10-18')));te=np.flatnonzero(h>=B('2026-10-18'));assert tuple(map(len,[tr,va,te]))==(6376996,361263,354233)
params=dict(objective='regression',metric='rmse',learning_rate=.08,num_leaves=31,min_data_in_leaf=50,lambda_l1=0.,lambda_l2=1.,num_threads=4,seed=42,verbosity=-1,force_col_wise=True,feature_pre_filter=False)
# identical feature and training window; direct signed target, never clip signed output
xt=np.empty((len(tr),len(names)),np.float32,order='F')
for j in range(len(names)):xt[:,j]=X[tr,j]
xv=np.asfortranarray(X[va]);xe=np.asfortranarray(X[te]);del X;gc.collect()
print('training',xt.shape,flush=True);ds=lgb.Dataset(xt,label=y[tr,1]-y[tr,0],feature_name=names,free_raw_data=True);m=lgb.train(params,ds,num_boost_round=240);m.save_model(str(o/'direct_net_240.txt'));del ds,xt;gc.collect();print('trained',flush=True)
# preserve original paired predictions and compare net forecasts, then reconcile to nonnegative pair
rows=[]; daily=[]; bootstrap=[]; snapshots={}
for label,ix,xx in [('validation',va,xv),('old_test',te,xe)]:
 old=np.load(prev/'results'/f'{label}_pred.npz');actual=y[ix]; assert np.array_equal(old['actual'],actual) and np.array_equal(old['station'],s[ix]) and np.array_equal(old['hour'],h[ix]);pair=old['pred'];net=actual[:,1]-actual[:,0];a=pair[:,1]-pair[:,0];d=m.predict(xx,num_threads=4);total=pair.sum(1)
 snapshots[label]=(old,actual,net,a,d,total)
 # fixed candidates; choose blend only on validation net RMSE (no use of existing test for selection)
 for w in [0,.25,.5,.75,1]:
  pred=(1-w)*a+w*d;v=np.maximum(total,np.abs(pred));rp=np.column_stack(((v-pred)/2,(v+pred)/2));e=actual-rp;err=net-pred;rm=np.sqrt(np.mean(e**2,0));rows.append(dict(period=label,direct_weight=w,n=len(net),net_RMSE=np.sqrt(np.mean(err**2)),net_MAE=np.mean(np.abs(err)),net_bias=np.mean(pred-net),rent_RMSE=rm[0],ret_RMSE=rm[1],mean_RMSE=rm.mean(),high_net_RMSE=np.sqrt(np.mean(err[np.abs(net)>=5]**2)),high_net_n=np.sum(np.abs(net)>=5)))
 # raw direct vs separate and selected are evaluated further below
 print(label,[(r['direct_weight'],r['net_RMSE']) for r in rows if r['period']==label],flush=True)
df=pd.DataFrame(rows);df.to_csv(o/'direct_comparison.csv',index=False);w=float(df[df.period=='validation'].sort_values(['net_RMSE','direct_weight']).iloc[0].direct_weight);(o/'selected_weight.txt').write_text(str(w));print('selected weight',w,flush=True)
for label,(old,actual,net,a,d,total) in snapshots.items():
 pred=(1-w)*a+w*d;v=np.maximum(total,np.abs(pred));rp=np.column_stack(((v-pred)/2,(v+pred)/2));assert (rp>=-1e-10).all() and np.allclose(rp[:,1]-rp[:,0],pred);days=old['hour']//24;dd=np.unique(days)
 for name,pp in [('direct',d),('selected',pred)]:
  delta=(net-pp)**2-(net-a)**2;sums=np.array([delta[days==k].sum() for k in dd]);cnt=np.array([(days==k).sum() for k in dd]);
  for k,ss,nn in zip(dd,sums,cnt):daily.append(dict(period=label,model=name,day=str(start+pd.Timedelta(days=int(k)))[:10],n=nn,mse_diff=ss/nn))
  for block in [1,2]:
   rng=np.random.default_rng(42);ii=rng.integers(0,len(dd),size=(10000,int(np.ceil(len(dd)/block))));ixx=((ii[:,:,None]+np.arange(block))%len(dd)).reshape(10000,-1)[:,:len(dd)];bs=sums[ixx].sum(1)/cnt[ixx].sum(1);lo,hi=np.quantile(bs,[.025,.975]);bootstrap.append(dict(period=label,model=name,block_days=block,mse_diff=delta.mean(),lower=lo,upper=hi))
 np.savez_compressed(o/f'{label}_pred.npz',station=old['station'],hour=old['hour'],actual=actual,ids=old['ids'],base=old['base'],pair=old['pred'],direct=d,selected=rp)
pd.DataFrame(daily).to_csv(o/'direct_daily.csv',index=False);pd.DataFrame(bootstrap).to_csv(o/'direct_bootstrap.csv',index=False);print('done',flush=True)
