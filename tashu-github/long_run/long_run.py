from stock_run import ids,dist,days,val,inits,TOTAL,COLS
from tashu10.continuous_model import run
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np,pandas as pd
from pathlib import Path
O=Path(__file__).resolve().parent/'results'
O.mkdir(parents=True,exist_ok=True)
policies={'none':(0,-1.),'pair':(7,-1.),'multi':(7,.1)}
init=inits['weighted80']
cols=['period','mode','policy','date','order','start_stock','start_pool','start_empty']+COLS+['unmatched_returns','end_pool','multi_routes','multi_moved','end_empty']
def evaluate(task):
    period,mode,policy,order=task
    ds=val+days if period=='28d' else days
    f,e=policies[policy]; stock=init.copy(); rows=[]; stocks=[]
    for date,a,p,act in ds:
        if mode=='reset':stock=init.copy()
        start=stock.copy(); m,l,n3,m3,end=run(a,p,act,dist,f,order,stock,TOTAL,handling=1.,extra=e)
        assert m[0]==a[:,:,0].sum() and m[1]==a[:,:,1].sum()
        assert int(end.sum())+int(m[18])==TOTAL and (end>=0).all()
        assert int(end.sum())==int(start.sum()+m[1]-m[17]-m[0]+m[2])
        rows.append([period,mode,policy,date,order,start.sum(),TOTAL-start.sum(),(start==0).sum(),*m,n3,m3,(end==0).sum()]); stocks.append(end.copy()); stock=end
    print('finished',task,flush=True)
    return rows,stocks
if __name__=='__main__':
    date,a,p,act=days[0]; run(a,p,act,dist,0,0,init,TOTAL,handling=1.,extra=-1.)
    tasks=[('28d',mode,policy,order) for order in [0,1] for mode in ['reset','carry'] for policy in policies]+[('14d','carry',policy,0) for policy in policies]+[('14d','carry',policy,1) for policy in policies]
    rows=[]; stocks={}
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as ex:
        for task,(rr,ss) in zip(tasks,ex.map(evaluate,tasks)):
            rows+=rr; stocks['_'.join(map(str,task))]=np.stack(ss)
            pd.DataFrame(rows,columns=cols).to_csv(O/'daily.csv',index=False)
            np.savez_compressed(O/'end_inventory.npz',ids=ids[:-1],**stocks)
