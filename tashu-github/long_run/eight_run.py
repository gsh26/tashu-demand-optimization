from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from tashu10.continuous_model import run
from tashu9.route_sim import COLS
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
ROOT=Path(__file__).resolve().parent; I=ROOT/'eight'; O=Path(__file__).resolve().parent/'results'; TOTAL=6058
O.mkdir(parents=True,exist_ok=True)
policies={'none':(0,-1.),'pair':(7,-1.),'multi':(7,.1)}
cols=['period','mode','policy','date','order','start_stock','start_pool','start_empty']+COLS+['unmatched_returns','end_pool','multi_routes','multi_moved','end_empty']
def load(label):
 z=dict(np.load(I/f'{label}_pred.npz')); ids=z['ids']; s=pd.read_csv(ROOT/'tashu_inputs'/'station_table.csv').set_index('station_id'); coords=s.reindex(list(ids)+['ST0001'])[['lat','lon']].to_numpy();assert np.isfinite(coords).all();rad=np.radians(coords);xyz=np.column_stack([np.cos(rad[:,0])*np.cos(rad[:,1]),np.cos(rad[:,0])*np.sin(rad[:,1]),np.sin(rad[:,0])]);dist=6371*2*np.arcsin(np.clip(cdist(xyz,xyz)/2,0,1));out=[]
 for d in np.unique(z['hour']//24):
  mask=z['hour']//24==d;h=z['hour'][mask]%24-5;ss=z['station'][mask];a=np.zeros((19,len(ids),2),np.int32);p=np.zeros_like(a,dtype=np.float64);act=np.zeros(a.shape[:2],bool);a[h,ss]=z['actual'][mask];p[h,ss]=z['selected'][mask];act[h,ss]=True;assert act.sum()==mask.sum();out.append((str(pd.Timestamp('2025-12-01')+pd.Timedelta(days=int(d)))[:10],a,p,act))
 return ids,dist,out
ids,dist,days=load('evaluation');_,_,val=load('validation');assert len(days)==56 and len(val)==14
active=np.any(np.stack([act.any(0) for _,_,_,act in val]),axis=0);vol=sum(a.sum(axis=(0,2)) for _,a,_,_ in val)
init=active.astype(np.int64);w=np.where(active,np.sqrt(vol+1),0.);x=(round(TOTAL*.8)-init.sum())*w/w.sum();init+=np.floor(x).astype(int);left=round(TOTAL*.8)-init.sum();ii=np.argsort(-(x-np.floor(x)),kind='stable')[:left];init[ii]+=1;assert init.sum()==4846

def evaluate(task):
 mode,policy,order=task;f,e=policies[policy];stock=init.copy();rows=[];stocks=[]
 for date,a,p,act in days:
  if mode=='reset':stock=init.copy()
  start=stock.copy();m,l,n3,m3,end=run(a,p,act,dist,f,order,stock,TOTAL,handling=1.,extra=e);assert m[0]==a[:,:,0].sum() and m[1]==a[:,:,1].sum() and int(end.sum())+int(m[18])==TOTAL and (end>=0).all();assert int(end.sum())==int(start.sum()+m[1]-m[17]-m[0]+m[2]);rows.append(['56d',mode,policy,date,order,start.sum(),TOTAL-start.sum(),(start==0).sum(),*m,n3,m3,(end==0).sum()]);stocks.append(end.copy());stock=end
 print('finished',task,flush=True);return rows,stocks
if __name__=='__main__':
 date,a,p,act=days[0];run(a,p,act,dist,0,0,init,TOTAL,handling=1.,extra=-1.)
 tasks=[(mode,policy,order) for order in [0,1] for mode in ['reset','carry'] for policy in policies];rows=[];stocks={}
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as ex:
  for task,(rr,ss) in zip(tasks,ex.map(evaluate,tasks)):
   rows+=rr;stocks['_'.join(map(str,task))]=np.stack(ss);pd.DataFrame(rows,columns=cols).to_csv(O/'eight_daily.csv',index=False);np.savez_compressed(O/'eight_end_inventory.npz',ids=ids,**stocks)
 pd.DataFrame({'station_id':ids,'active':active,'volume':vol,'init':init}).to_csv(O/'eight_initial.csv',index=False)
