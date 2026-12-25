from stock_run import ids,dist,days,val,inits,TOTAL,COLS
from tashu10.capacity_model import run
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
import numpy as np,pandas as pd,time
days=val; O=Path(__file__).resolve().parent/'validation_results';O.mkdir(exist_ok=True)
S=[('base',15,.25,.05),('cap10',10,.25,.05),('cap20',20,.25,.05),('inventory_low',15,.125,.05),('inventory_high',15,.5,.05),('time_low',15,.25,.025),('time_high',15,.25,.1),('rent_only',15,0.,0.)]
HEAD=['scenario','capacity','inventory_weight','time_weight','date']+COLS+['unmatched_returns','end_pool','own_overflow','own_shortfall','multi_routes','multi_moved','peak_load','max_route_stops','completed_routes']
def task(x):
    name,cap,b,w,idx=x;date,a,p,act=days[idx]
    m,l,n3,m3=run(a,p,act,dist,7,0,inits['weighted80'],TOTAL,pen=w,buf=b,handling=1.,extra=.1,cap=cap)
    assert m[0]==a[:,:,0].sum() and m[1]==a[:,:,1].sum()
    assert (l[:,9:11]>=0).all() and (l[:,9:11]<=cap).all()
    assert m[15]+m[18]==TOTAL
    return [name,cap,b,w,date,*m,n3,m3,int(l[:,9:11].max()) if len(l) else 0,int(l[:,11].max()) if len(l) else 0,int(m[11])]
if __name__=='__main__':
    t=time.time();print('warmup',task((*S[0],0)),flush=True)
    tasks=[(*s,d) for s in S for d in range(len(days))];rows=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as ex:
        for i,r in enumerate(ex.map(task,tasks),1):
            rows.append(r);pd.DataFrame(rows,columns=HEAD).to_csv(O/'daily.csv',index=False)
            if i%14==0:print(i,r[0],time.time()-t,flush=True)
    df=pd.DataFrame(rows,columns=HEAD);g=df.groupby(HEAD[:4],as_index=False).agg({**{x:'sum' for x in HEAD[5:-3]},'peak_load':'max','max_route_stops':'max','completed_routes':'sum'})
    g['imbalance']=g[COLS[3]]+g[COLS[4]];g['common_score']=g.unmet+.25*g.imbalance+.05*g.busy_min;g['unmet_reduction_pct']=(14688-g.unmet)/14688*100;g.to_csv(O/'summary.csv',index=False);print(g[['scenario','unmet','imbalance','busy_min','common_score','peak_load']].to_string(index=False),flush=True)
