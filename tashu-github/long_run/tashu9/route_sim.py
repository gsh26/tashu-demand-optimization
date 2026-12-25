"""Fleet constrained rolling dispatch; fixed hourly forecasts; soft inventory bands."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from numba import njit
P=Path(__file__).resolve().parent; O=P/'results'; ROOT=P.parent
@njit
def loss(x,r,t,b):
    e1=max(x-r,0.)+t;e2=max(x+t-r,0.)
    return .5*(max(r-x,0.)+max(r-x-t,0.)+b*(max(5-e1,0.)+max(e1-15,0.)+max(5-e2,0.)+max(e2-15,0.)))
@njit
def top(g,k):
    vs=np.full(k,-1e12);ix=np.full(k,-1,np.int64)
    for i in range(len(g)):
        v=g[i]
        if v<=vs[-1]:continue
        j=k-1
        while j>0 and v>vs[j-1]:vs[j]=vs[j-1];ix[j]=ix[j-1];j-=1
        vs[j]=v;ix[j]=i
    return ix
@njit
def travel(d,s,f):return int(np.ceil(d*f/s*12-1e-10))
@njit
def choose(inv,active,locked,pr,loc,dist,speed,factor,handling,remain,pen,buf,minspeed):
    n=len(inv);g1=np.full(n,-1e10);g2=np.full(n,-1e10);dg=np.full((n,16),-1e10);rg=np.full((n,16),-1e10)
    for i in range(n):
        if not active[i] or locked[i]:continue
        x=inv[i];r=pr[i,0];t=pr[i,1];b=loss(x,r,t,buf)
        for q in range(1,16):
            if q<=x:
                dg[i,q]=b-loss(x-q,r,t,buf);g1[i]=max(g1[i],dg[i,q])
            rg[i,q]=b-loss(x+q,r,t,buf);g2[i]=max(g2[i],rg[i,q])
        g1[i]-=pen*travel(dist[loc,i],speed,factor)*5
    donors=top(g1,16);recips=top(g2,16);best=1e-8;bi=-1;bj=-1;bq=0;ba=0;bb=0;bh=0
    for i in donors:
        if i<0 or g1[i]<-1e9:continue
        a=travel(dist[loc,i],speed,factor)
        for j in recips:
            if j<0 or i==j or g2[j]<-1e9 or dist[i,j]>3.:continue
            b=travel(dist[i,j],speed,factor);back=travel(dist[j,n],minspeed,factor)
            for q in range(1,min(15,inv[i])+1):
                h=max(1,int(np.ceil(q*handling/5-1e-10)))
                if a+b+2*h+back>remain:continue
                score=dg[i,q]+rg[j,q]-pen*5*(a+b+2*h)
                if score>best:best=score;bi=i;bj=j;bq=q;ba=a;bb=b;bh=h
    return bi,bj,bq,ba,bb,bh
@njit
def instant(inv,active,pr,dist,buf):
    n=len(inv);direction=np.zeros(n,np.int8);moved=0;km=0.
    for step in range(100):
        g1=np.full(n,-1e10);g2=np.full(n,-1e10)
        for i in range(n):
            if not active[i]:continue
            x=inv[i];r=pr[i,0];t=pr[i,1];b=loss(x,r,t,buf)
            if x>0 and direction[i]<=0:g1[i]=b-loss(x-1,r,t,buf)
            if direction[i]>=0:g2[i]=b-loss(x+1,r,t,buf)
        aa=top(g1,16);bb=top(g2,16);best=1e-8;ii=-1;jj=-1
        for i in aa:
            if i<0:continue
            for j in bb:
                if j<0 or i==j or dist[i,j]>3.:continue
                g=g1[i]+g2[j]-.1*dist[i,j]
                if g>best:best=g;ii=i;jj=j
        if ii<0:break
        inv[ii]-=1;inv[jj]+=1;direction[ii]=-1;direction[jj]=1;moved+=1;km+=dist[ii,jj]
    return moved,km
@njit
def run_day(actual,pred,active,dist,fleet,pen,buf,factor,handling,peak,offpeak,order,mode):
    n=actual.shape[1];inv=np.full(n,10,np.int64);loc=np.full(fleet,n,np.int64);don=np.full(fleet,-1,np.int64);rec=np.full(fleet,-1,np.int64);pickat=np.full(fleet,-1,np.int64);dropat=np.full(fleet,-1,np.int64);planned=np.zeros(fleet,np.int64);cargo=np.zeros(fleet,np.int64);locked=np.zeros(n,np.bool_);busy=np.zeros(fleet,np.int64);start=np.zeros(fleet,np.int64);origin=np.zeros(fleet,np.int64)
    m=np.zeros(17);used=np.zeros(fleet,np.bool_);logs=np.zeros((10000,10));lc=0
    for tick in range(229):
        hour=tick//12;sub=tick%12
        for k in range(fleet):
            if pickat[k]==tick:
                i=don[k];q=min(planned[k],inv[i]);inv[i]-=q;cargo[k]=q;locked[i]=False;loc[k]=i
                if q<planned[k]:m[12]+=1
                assert cargo[k]<=15 and inv[i]>=0
            if dropat[k]==tick:
                j=rec[k];q=cargo[k];inv[j]+=q;cargo[k]=0;locked[j]=False;loc[k]=j;m[7]+=q;m[14]+=q*dist[don[k],j];m[11]+=1
                logs[lc,0]=k;logs[lc,1]=origin[k];logs[lc,2]=don[k];logs[lc,3]=j;logs[lc,4]=planned[k];logs[lc,5]=q;logs[lc,6]=start[k];logs[lc,7]=pickat[k];logs[lc,8]=dropat[k];logs[lc,9]=0;lc+=1
                don[k]=-1;rec[k]=-1;pickat[k]=-1;dropat[k]=-1
        if tick==96 or tick==192 or tick==228:
            for k in range(fleet):assert loc[k]==n and cargo[k]==0 and busy[k]<=tick and don[k]<0
        if tick==228:break
        if mode==2 and sub==0:
            q,km=instant(inv,active[hour],pred[hour],dist,buf);m[7]+=q;m[14]+=km
        if mode==1:
            limit=96 if tick<96 else 192 if tick<192 else 228;clock=hour+5;speed=peak if (7<=clock<10 or 17<=clock<20) else offpeak
            for k in range(fleet):
                if busy[k]>tick or don[k]>=0:continue
                assert cargo[k]==0
                i,j,q,a,b,h=choose(inv,active[hour],locked,pred[hour],loc[k],dist,speed,factor,handling,limit-tick,pen,buf,min(peak,offpeak))
                if i>=0:
                    assert q<=15 and q>=1 and not locked[i] and not locked[j]
                    locked[i]=True;locked[j]=True;don[k]=i;rec[k]=j;planned[k]=q;pickat[k]=tick+a+h;dropat[k]=tick+a+h+b+h;busy[k]=dropat[k];used[k]=True;start[k]=tick;origin[k]=loc[k]
                    m[8]+=(dist[loc[k],i]+dist[i,j])*factor;m[9]+=(a+b)*5;m[10]+=2*h*5;m[16]+=(a+b+2*h)*5
                elif loc[k]!=n and limit-tick<=travel(dist[loc[k],n],min(peak,offpeak),factor)+1:
                    a=travel(dist[loc[k],n],speed,factor);assert tick+a<=limit
                    m[8]+=dist[loc[k],n]*factor;m[9]+=a*5;m[16]+=a*5;busy[k]=tick+a
                    logs[lc,0]=k;logs[lc,1]=loc[k];logs[lc,2]=n;logs[lc,3]=n;logs[lc,4]=0;logs[lc,5]=0;logs[lc,6]=tick;logs[lc,7]=tick+a;logs[lc,8]=tick+a;logs[lc,9]=1;lc+=1;loc[k]=n
        before=inv.sum()+cargo.sum();rent=0;ret=0;unmet=0
        for i in range(n):
            if not active[hour,i]:continue
            aa=actual[hour,i,0];bb=actual[hour,i,1];o=(i*7+hour*5)%12;v=(i*5+hour*7+3)%12
            r=((sub+1)*aa+o)//12-(sub*aa+o)//12;t=((sub+1)*bb+v)//12-(sub*bb+v)//12
            if order==0:served=min(inv[i],r);inv[i]-=served;inv[i]+=t
            else:inv[i]+=t;served=min(inv[i],r);inv[i]-=served
            rent+=r;ret+=t;unmet+=r-served
            if sub==11:
                m[3]+=max(inv[i]-15,0);m[4]+=max(5-inv[i],0);m[5]+=max(inv[i]-20,0);m[6]+=inv[i]==0
        assert inv.sum()+cargo.sum()==before+ret-rent+unmet
        m[0]+=rent;m[1]+=ret;m[2]+=unmet;assert np.min(inv)>=0
    m[13]=used.sum();m[15]=inv.sum();assert m[15]==n*10+m[1]-m[0]+m[2]
    return m,logs[:lc]
def load(period):
    z=dict(np.load(ROOT/'tashu8'/'results'/f'{period}_pred.npz'));ids=z['ids'];s=pd.read_csv(ROOT/'tashu_inputs'/'station_table.csv').set_index('station_id');coords=s.reindex(list(ids)+['ST0001'])[['lat','lon']].to_numpy();assert np.isfinite(coords).all();rad=np.radians(coords);xyz=np.column_stack([np.cos(rad[:,0])*np.cos(rad[:,1]),np.cos(rad[:,0])*np.sin(rad[:,1]),np.sin(rad[:,0])]);dist=6371*2*np.arcsin(np.clip(cdist(xyz,xyz)/2,0,1));out=[]
    for d in np.unique(z['hour']//24):
        mask=z['hour']//24==d;h=z['hour'][mask]%24-5;ss=z['station'][mask];a=np.zeros((19,len(ids),2),np.int32);p=np.zeros_like(a,dtype=np.float64);act=np.zeros(a.shape[:2],bool);a[h,ss]=z['actual'][mask];p[h,ss]=z['selected'][mask];act[h,ss]=True;assert act.sum()==mask.sum();out.append((str(pd.Timestamp('2025-12-01')+pd.Timedelta(days=int(d)))[:10],a,p,act))
    return np.concatenate([ids,['ST0001']]),dist,out
COLS=['observed_rent','observed_return','unmet','overflow15_bike_hours','shortfall5_bike_hours','overflow20_bike_hours','empty_station_hours','moved','vehicle_km_proxy','drive_min','handling_min','jobs','partial_jobs','used_vehicle_days','bike_km','end_stock','busy_min']
KEYS=['period','scenario','fleet','penalty','buffer','factor','handling','peak','offpeak','order','date']
def main():
    daily=[];routes=[]
    def save():
        df=pd.DataFrame(daily,columns=KEYS+COLS);df.to_csv(O/'daily.csv',index=False);g=df.groupby(KEYS[:-1],as_index=False)[COLS].sum();g['common_score']=g.unmet+.25*(g.overflow15_bike_hours+g.shortfall5_bike_hours)+.05*g.busy_min;g.to_csv(O/'summary.csv',index=False);return g
    def evaluate(period,data,name,fleet,pen=.05,buf=.25,factor=1.3,handling=.5,peak=20.,offpeak=30.,order=0,mode=1,record=False):
        ids,dist,days=data;tot=np.zeros(17)
        for date,a,p,act in days:
            m,l=run_day(a,p,act,dist,fleet,pen,buf,factor,handling,peak,offpeak,order,mode);assert m[0]==a[:,:,0].sum() and m[1]==a[:,:,1].sum();tot+=m;daily.append([period,name,fleet,pen,buf,factor,handling,peak,offpeak,order,date,*m])
            if record:
                for k,fr,i,j,q,v,st,pt,dt,typ in l:routes.append([date,int(k)+1,ids[int(fr)],ids[int(i)],ids[int(j)],int(q),int(v),int(st)*5+300,int(pt)*5+300,int(dt)*5+300,'return' if typ else 'transfer'])
        save();print(period,name,fleet,pen,order,tot[[2,3,4,7,8,9,10]],flush=True)
    val=load('validation');test=load('old_test')
    for pen in [.02,.05,.1]:evaluate('validation',val,'fleet_tune',7,pen=pen)
    g=save();win=float(g.loc[g.common_score.idxmin(),'penalty']);(O/'selected.txt').write_text(str(win));print('WIN',win,flush=True)
    for period,data in [('old_test',test),('validation',val)]:
        for order in [0,1]:
            evaluate(period,data,'none',0,pen=win,order=order,mode=0)
            if period=='old_test':evaluate(period,data,'instant',0,pen=win,order=order,mode=2)
            for fleet in ([7] if period=='validation' else [5,7,10,15]):evaluate(period,data,'fleet',fleet,pen=win,order=order,record=period=='old_test' and fleet==7 and order==0)
    for name,fac,hand,pk,op in [('slow',1.5,1.,15.,25.),('fast',1.2,.25,25.,35.)]:evaluate('old_test',test,name,7,pen=win,factor=fac,handling=hand,peak=pk,offpeak=op)
    pd.DataFrame(routes,columns=['date','truck','from_station','pickup_station','drop_station','planned_bikes','moved_bikes','dispatch_minute','pickup_complete_minute','drop_complete_minute','type']).to_csv(O/'routes.csv',index=False)
    df=pd.DataFrame(daily,columns=KEYS+COLS);res=[]
    for order in [0,1]:
        a=df[(df.period=='old_test')&(df.scenario=='none')&(df.order==order)].sort_values('date')
        for f in [5,7,10,15]:
            b=df[(df.period=='old_test')&(df.scenario=='fleet')&(df.order==order)&(df.fleet==f)].sort_values('date');assert list(a.date)==list(b.date)
            for metric in ['unmet','overflow15_bike_hours']:
                delta=b[metric].to_numpy()-a[metric].to_numpy();n=len(delta);rng=np.random.default_rng(42)
                for block in [1,2]:
                    ix=rng.integers(0,n,(10000,int(np.ceil(n/block))));ix=((ix[:,:,None]+np.arange(block))%n).reshape(10000,-1)[:,:n];lo,hi=np.quantile(delta[ix].mean(1),[.025,.975]);res.append([order,f,metric,block,delta.mean(),lo,hi])
    pd.DataFrame(res,columns=['order','fleet','metric','block','daily_difference','lower','upper']).to_csv(O/'bootstrap.csv',index=False)
if __name__=='__main__':main()
