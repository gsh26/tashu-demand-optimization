from stock_run import ids,dist,days,val,inits,TOTAL,COLS,alloc
from tashu10.capacity_model import run
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
import numpy as np,pandas as pd,time
O=Path(__file__).resolve().parent/'operational_results';O.mkdir(exist_ok=True)
# All at final handling 60 sec, except as stated; vary one factor only.
S=[('base',7,.8,.1),('fleet5',5,.8,.1),('fleet10',10,.8,.1),('initial70',7,.7,.1),('initial90',7,.9,.1),('initial100',7,1.,.1),('extra0',7,.8,0.),('extra02',7,.8,.2)]
HEAD=['scenario','fleet','initial_fraction','extra_visit_weight','date']+COLS+['unmatched_returns','end_pool','own_overflow','own_shortfall','multi_routes','multi_moved','peak_load','max_route_stops','logged_stops','partial_pickups']
initials={pct:alloc(pct,True) for pct in [.7,.8,.9,1.]}
def task(x):
    name,f,pct,e,idx=x;date,a,p,act=days[idx]
    m,l,n3,m3=run(a,p,act,dist,f,0,initials[pct],TOTAL,handling=1.,extra=e,cap=15)
    assert m[0]==a[:,:,0].sum() and m[1]==a[:,:,1].sum()
    assert (l[:,9:11]>=0).all() and (l[:,9:11]<=15).all()
    assert (l[:,0]>=0).all() and (l[:,0]<f).all()
    assert (l[:,8]>=l[:,7]).all() and (l[:,8]<=228).all()
    assert m[15]+m[18]==TOTAL
    return [name,f,pct,e,date,*m,n3,m3,int(l[:,9:11].max()) if len(l) else 0,int(l[:,11].max()) if len(l) else 0,len(l),int(m[12])]
if __name__=='__main__':
    t=time.time();print('warmup',task((*S[0],0)),flush=True)
    tasks=[(*s,d) for s in S for d in range(len(days))];rows=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as ex:
        for i,r in enumerate(ex.map(task,tasks),1):
            rows.append(r);pd.DataFrame(rows,columns=HEAD).to_csv(O/'daily.csv',index=False)
            if i%14==0:print(i,r[0],time.time()-t,flush=True)
    df=pd.DataFrame(rows,columns=HEAD);g=df.groupby(HEAD[:4],as_index=False).agg({**{x:'sum' for x in HEAD[5:-4]},'peak_load':'max','max_route_stops':'max','logged_stops':'sum','partial_pickups':'sum'})
    g['imbalance']=g[COLS[3]]+g[COLS[4]];g['common_score']=g.unmet+.25*g.imbalance+.05*g.busy_min;g['unmet_reduction_pct']=(12176-g.unmet)/12176*100;g['combined_unserved']=g.unmet+g.unmatched_returns;g.to_csv(O/'summary.csv',index=False);print(g[['scenario','unmet','unmatched_returns','imbalance','busy_min','common_score','peak_load']].to_string(index=False),flush=True)
