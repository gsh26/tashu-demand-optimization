from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
D=p/'new_results'; d=pd.concat([pd.read_csv(D/'daily.csv'),pd.read_csv(p/'validation_results/daily.csv')],ignore_index=True)
g=d.groupby(['scenario','capacity','inventory_weight','time_weight']).agg(unmet=('unmet','sum'),overflow=('overflow15_bike_hours','sum'),shortfall=('shortfall5_bike_hours','sum'),busy_min=('busy_min','sum'),jobs=('jobs','sum'),multi_routes=('multi_routes','sum'),moved=('moved','sum'),unmatched_returns=('unmatched_returns','sum'),peak_load=('peak_load','max'),max_route_stops=('max_route_stops','max'),vehicle_km_proxy=('vehicle_km_proxy','sum')).reset_index();g['imbalance']=g.overflow+g.shortfall;g['common_score']=g.unmet+.25*g.imbalance+.05*g.busy_min;g['unmet_reduction_pct']=(26864-g.unmet)/26864*100;g['score_reduction_pct']=(138017-g.common_score)/138017*100;g.to_csv(D/'summary_28d.csv',index=False);d.to_csv(D/'daily_28d.csv',index=False)
x=pd.read_csv(D/'period_daily_28d.csv');out=[]
for n,start in [(14,'2026-10-18'),(21,'2026-10-11'),(28,'2026-10-04')]:
 d=x[x.date>=start];g=d.groupby('policy',as_index=False)[['unmet','observed_rent','inventory_imbalance','busy_min','score','jobs','multi_routes','multi_moved','moved','unmatched_returns']].sum();g.insert(0,'days',n);g.insert(1,'start',start);g['end']='2026-10-31';g['unmet_reduction_pct']=(1-g.unmet/g.loc[g.policy=='none','unmet'].iloc[0])*100;g['score_reduction_pct']=(1-g.score/g.loc[g.policy=='none','score'].iloc[0])*100;g['multi_share_pct']=g.multi_routes/g.jobs.where(g.jobs>0)*100;out.append(g)
pd.concat(out).to_csv(D/'period_comparison.csv',index=False)
