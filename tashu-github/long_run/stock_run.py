from pathlib import Path
import sys,os
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
ROOT=Path(__file__).resolve().parent; O=ROOT/'final_results';sys.path.insert(0,str(ROOT/'tashu10'))
from stock_model import load,run,COLS
ids,dist,days=load('old_test');vids,_,val=load('validation');assert np.array_equal(ids,vids)
# A fixed reference distribution from the preceding validation interval, not evaluation days.
active=np.any(np.stack([act.any(0) for _,_,_,act in val]),axis=0)
vol=sum(a.sum(axis=(0,2)) for _,a,_,_ in val);assert np.all(vol[~active]==0)
TOTAL=6058

def alloc(pct,weighted):
    target=round(TOTAL*pct);out=active.astype(np.int64);w=np.where(active,np.sqrt(vol+1) if weighted else 1.,0.);x=(target-out.sum())*w/w.sum();out+=np.floor(x).astype(int);left=target-out.sum();ii=np.argsort(-(x-np.floor(x)),kind='stable')[:left];out[ii]+=1;assert out.sum()==target and (out[~active]==0).all();return out
inits={'weighted90':alloc(.9,True),'uniform90':alloc(.9,False),'weighted80':alloc(.8,True),'weighted100':alloc(1.,True)}
cols=['allocation','fleet','order','date']+COLS+['unmatched_returns','end_pool','multi_routes','multi_moved']
logcols=['date','allocation','fleet','order','truck','route_id','stop','from_station','station','planned_signed','actual_signed','start_min','complete_min','load_before','load_after','route_stops','is_depot_return']
def work(task):
    typ,f,order,idx=task;date,a,p,act=days[idx]
    m,l,n3,m3=run(a,p,act,dist,f,order,inits[typ],TOTAL,extra=.1)
    assert m[0]==a[:,:,0].sum() and m[1]==a[:,:,1].sum()
    rr=[[date,typ,f,order,int(k)+1,int(rid),int(h)+1,ids[int(fr)],ids[int(i)],int(q),int(v),int(st)*5+300,int(dt)*5+300,int(cb),int(ca),int(ln),int(ret)] for k,rid,h,fr,i,q,v,st,dt,cb,ca,ln,ret in l]
    return [typ,f,order,date,*m,n3,m3],rr
if __name__=='__main__':
    pd.DataFrame({'station_id':ids[:-1],'historical_active':active,'historical_volume':vol,**inits}).to_csv(O/'initial_stock.csv',index=False)
    row,rr=work(('weighted90',7,0,0));print('warmup',row[:8],flush=True)
    tasks=[('weighted90',f,o,d) for f in [0,5,7,10,15] for o in [0,1] for d in range(len(days))]+[(typ,f,o,d) for typ in ['uniform90','weighted80','weighted100'] for f in [0,7] for o in [0,1] for d in range(len(days))]
    daily=[];logs=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as ex:
        for ix,(row,rr) in enumerate(ex.map(work,tasks,chunksize=1),1):
            daily.append(row);logs.extend(rr)
            if ix%14==0 or ix==len(tasks):
                pd.DataFrame(daily,columns=cols).to_csv(O/'stock_daily.csv',index=False);pd.DataFrame(logs,columns=logcols).to_csv(O/'stock_routes.csv',index=False);print('done',ix,'/',len(tasks),flush=True)
