import numpy as np,pandas as pd
from pathlib import Path
O=Path(__file__).resolve().parent/'results';d=pd.read_csv(O/'daily.csv');d=pd.concat([d,pd.read_csv(O/'eight_daily.csv')],ignore_index=True) if (O/'eight_daily.csv').exists() else d; d['inventory_imbalance']=d.overflow15_bike_hours+d.shortfall5_bike_hours;d['score']=d.unmet+.25*d.inventory_imbalance+.05*d.busy_min;d['daytype']=np.where(pd.to_datetime(d.date).dt.dayofweek<5,'weekday','weekend'); d['combined_unserved_events']=d.unmet+d.unmatched_returns
# check baseline reproduction and continuity by comparing actual arrays
for key,g in d.groupby(['period','mode','order']):
    for field in ['observed_rent','observed_return']:
        assert (g.pivot(index='date',columns='policy',values=field).nunique(axis=1)==1).all()
    if key[1]=='carry':
        for _,x in g.groupby('policy'):
            x=x.sort_values('date'); assert np.array_equal(x.start_stock.values[1:],x.end_stock.values[:-1]); assert np.array_equal(x.start_pool.values[1:],x.end_pool.values[:-1])
assert (d.start_stock+d.start_pool==6058).all() and (d.end_stock+d.end_pool==6058).all()
# append original 14 day reset subset, no duplicate computation
original=d[(d.period=='28d')&(d['mode']=='reset')&(d.date>='2026-10-18')].copy();original['period']='14d'; d=pd.concat([d,original],ignore_index=True)
assert list(original[original.order==0].groupby('policy').unmet.sum().loc[['none','pair','multi']])==[12176,11201,10958]
metrics=['unmet','observed_rent','unmatched_returns','observed_return','combined_unserved_events','inventory_imbalance','score','busy_min','moved','vehicle_km_proxy','jobs','multi_routes','multi_moved']
keys=['period','mode','order'];rows=[]; boot=[]; seg=[]; week=[]
for key,g in d.groupby(keys):
    n=g[g.policy=='none'].sort_values('date');
    for policy,h in g.groupby('policy'):
        h=h.sort_values('date'); sm=h[metrics].sum(); ns=n[metrics].sum();row=dict(zip(keys,key));row.update(policy=policy,days=len(h),**sm.to_dict(),unmet_reduction_pct=100*(1-sm.unmet/ns.unmet),score_reduction_pct=100*(1-sm.score/ns.score),unmet_rate_pct=100*sm.unmet/sm.observed_rent,unmatched_return_rate_pct=100*sm.unmatched_returns/sm.observed_return,end_stock=h.end_stock.iloc[-1],end_pool=h.end_pool.iloc[-1],days_end_pool_zero=(h.end_pool==0).sum());rows.append(row)
        for typ,j in h.groupby('daytype'):
            base=n[n.daytype==typ];seg.append({**dict(zip(keys,key)),'policy':policy,'daytype':typ,'days':len(j),'unmet':j.unmet.sum(),'baseline':base.unmet.sum(),'reduction_pct':100*(1-j.unmet.sum()/base.unmet.sum()),'unmatched_returns':j.unmatched_returns.sum()})
        for i in range(0,len(h),7):
            j=h.iloc[i:i+7];b=n.iloc[i:i+7];week.append({**dict(zip(keys,key)),'policy':policy,'week':i//7+1,'start':j.date.iloc[0],'end':j.date.iloc[-1],'unmet':j.unmet.sum(),'baseline':b.unmet.sum(),'reduction_pct':100*(1-j.unmet.sum()/b.unmet.sum())})
        if policy=='none':continue
        for comparator in ['none']+(['pair'] if policy=='multi' else []):
            c=g[g.policy==comparator].sort_values('date');delta=h.unmet.to_numpy()-c.unmet.to_numpy();nn=len(delta)
            for block in [2,7]:
                rng=np.random.default_rng(42);idx=rng.integers(0,nn,(10000,int(np.ceil(nn/block)))); idx=((idx[:,:,None]+np.arange(block))%nn).reshape(10000,-1)[:,:nn];lo,hi=np.quantile(delta[idx].mean(1),[.025,.975]);boot.append({**dict(zip(keys,key)),'policy':policy,'comparator':comparator,'block_days':block,'mean_daily_delta':delta.mean(),'ci_low':lo,'ci_high':hi,'days_improved':(delta<0).sum(),'days_equal':(delta==0).sum(),'days_worse':(delta>0).sum()})
pd.DataFrame(rows).to_csv(O/'summary.csv',index=False);pd.DataFrame(boot).to_csv(O/'paired_bootstrap.csv',index=False);pd.DataFrame(seg).to_csv(O/'weekday_weekend.csv',index=False);pd.DataFrame(week).to_csv(O/'weekly.csv',index=False);d.to_csv(O/'daily_analysis.csv',index=False)
print(pd.DataFrame(boot).query("policy=='multi' and comparator=='none' and block_days==7").to_string(index=False));print(pd.DataFrame(week).query("period=='28d' and mode=='reset' and policy=='multi'").to_string(index=False));print(pd.DataFrame(boot).query("period=='28d' and mode=='reset' and block_days==2").to_string(index=False))
