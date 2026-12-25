from pathlib import Path
import sys
import numpy as np,pandas as pd
from numba import njit
P=Path(__file__).resolve().parent;O=P/'results';sys.path.insert(0,str(P.parent/'tashu9'))
from route_sim import top,travel,load,COLS,run_day
@njit
def loss(x,r,t,b,lo,hi):
    e1=max(x-r,0.)+t;e2=max(x+t-r,0.)
    return .5*(max(r-x,0.)+max(r-x-t,0.)+b*(max(lo-e1,0.)+max(e1-hi,0.)+max(lo-e2,0.)+max(e2-hi,0.)))
@njit
def choose3(inv,active,locked,pr,loc,dist,speed,factor,handling,remain,pen,buf,minspeed,extra,lo,hi,radius,cap):
    n=len(inv);g1=np.full(n,-1e10);g2=np.full(n,-1e10);dg=np.full((n,cap+1),-1e10);rg=np.full((n,cap+1),-1e10)
    for i in range(n):
        if not active[i] or locked[i]:continue
        x=inv[i];r=pr[i,0];t=pr[i,1];b=loss(x,r,t,buf,lo,hi)
        for q in range(1,cap+1):
            if q<=x:
                dg[i,q]=b-loss(x-q,r,t,buf,lo,hi);g1[i]=max(g1[i],dg[i,q])
            rg[i,q]=b-loss(x+q,r,t,buf,lo,hi);g2[i]=max(g2[i],rg[i,q])
        g1[i]-=pen*travel(dist[loc,i],speed,factor)*5
    donors=top(g1,16);recips=top(g2,16);best=1e-8;bi=-1;bj=-1;bq=0;ba=0;bb=0;bh=0
    for i in donors:
        if i<0 or g1[i]<-1e9:continue
        a=travel(dist[loc,i],speed,factor)
        for j in recips:
            if j<0 or i==j or g2[j]<-1e9 or dist[i,j]>radius:continue
            b=travel(dist[i,j],speed,factor);back=travel(dist[j,n],minspeed,factor)
            for q in range(1,min(cap,inv[i])+1):
                h=max(1,int(np.ceil(q*handling/5-1e-10)))
                if a+b+2*h+back>remain:continue
                score=dg[i,q]+rg[j,q]-pen*5*(a+b+2*h)
                if score>best:best=score;bi=i;bj=j;bq=q;ba=a;bb=b;bh=h
    nodes=np.array([bi,bj,-1]);qs=np.array([bq,-bq,0]);length=2 if bi>=0 else 0
    if bi<0 or extra<0:return nodes,qs,length
    i=bi;j=bj;pairtime=ba+bb+2*bh
    for u in range(n):
        if u==i or u==j or not active[u] or locked[u]:continue
        if dist[i,u]>radius or dist[j,u]>radius:continue
        for kind in range(2):
            if kind==0 and g2[u]<=0:continue
            if kind==1 and (inv[u]<=0 or g1[u]+pen*travel(dist[loc,u],speed,factor)*5<=0):continue
            for swap in range(2):
                if kind==0:v=i;w=j if swap==0 else u;z=u if swap==0 else j
                else:v=i if swap==0 else u;w=u if swap==0 else i;z=j
                dur=travel(dist[loc,v],speed,factor)+travel(dist[v,w],speed,factor)+travel(dist[w,z],speed,factor)
                back=travel(dist[z,n],minspeed,factor)
                for q in range(1,cap):
                    for r in range(1,cap+1-q):
                        if kind==0:
                            if q+r>inv[v]:continue
                            x=q+r;y=-q;zz=-r;gain=dg[v,q+r]+rg[w,q]+rg[z,r]
                        else:
                            if q>inv[v] or r>inv[w]:continue
                            x=q;y=r;zz=-(q+r);gain=dg[v,q]+dg[w,r]+rg[z,q+r]
                        h=max(1,int(np.ceil(q*handling/5-1e-10)))+max(1,int(np.ceil(r*handling/5-1e-10)))+max(1,int(np.ceil((q+r)*handling/5-1e-10)))
                        if dur+h+back>remain:continue
                        score=gain-pen*5*(dur+h)-extra*5*max(0,dur+h-pairtime)
                        if score>best:best=score;nodes[0]=v;nodes[1]=w;nodes[2]=z;qs[0]=x;qs[1]=y;qs[2]=zz;length=3
    return nodes,qs,length
@njit
def run(a,p,act,dist,fleet,order,init,total,pen=.05,buf=.25,factor=1.3,handling=.5,peak=20.,offpeak=30.,extra=0.,lo=2.,hi=7.,radius=3.,cap=15):
    n=a.shape[1];inv=init.copy();pool=total-inv.sum();assert pool>=0;loc=np.full(fleet,n,np.int64);cargo=np.zeros(fleet,np.int64);locked=np.zeros(n,np.bool_);busy=np.zeros(fleet,np.int64);used=np.zeros(fleet,np.bool_)
    nodes=np.full((fleet,3),-1,np.int64);qty=np.zeros((fleet,3),np.int64);due=np.full((fleet,3),-1,np.int64);starts=np.zeros((fleet,3),np.int64);lens=np.zeros(fleet,np.int64);ptr=np.zeros(fleet,np.int64);routeid=np.zeros(fleet,np.int64);serial=0
    m=np.zeros(21);logs=np.zeros((20000,13));lc=0;multi=0;multi_moved=0
    for tick in range(229):
        hour=tick//12;sub=tick%12
        for k in range(fleet):
            if ptr[k]<lens[k] and due[k,ptr[k]]==tick:
                h=ptr[k];i=nodes[k,h];q=qty[k,h];before=cargo[k];fr=loc[k]
                if q>0:
                    v=min(q,inv[i]);inv[i]-=v;cargo[k]+=v
                    if v<q:m[12]+=1
                elif q<0:
                    v=-min(-q,cargo[k]);inv[i]-=v;cargo[k]+=v;m[7]-=v
                    if lens[k]==3:multi_moved-=v
                else:v=0
                assert 0<=cargo[k]<=cap
                if i<n:assert inv[i]>=0;locked[i]=False
                else:assert cargo[k]==0
                loc[k]=i
                logs[lc,0]=k;logs[lc,1]=routeid[k];logs[lc,2]=h;logs[lc,3]=fr;logs[lc,4]=i;logs[lc,5]=q;logs[lc,6]=v;logs[lc,7]=starts[k,h];logs[lc,8]=tick;logs[lc,9]=before;logs[lc,10]=cargo[k];logs[lc,11]=lens[k];logs[lc,12]=q==0;lc+=1;ptr[k]+=1
                if ptr[k]==lens[k]:
                    assert cargo[k]==0
                    if q!=0:m[11]+=1
                    lens[k]=0;ptr[k]=0
        if tick==96 or tick==192 or tick==228:
            for k in range(fleet):assert loc[k]==n and cargo[k]==0 and busy[k]<=tick and lens[k]==0
        if tick==228:break
        limit=96 if tick<96 else 192 if tick<192 else 228;clock=hour+5;speed=peak if (7<=clock<10 or 17<=clock<20) else offpeak
        for k in range(fleet):
            if busy[k]>tick or lens[k]>0:continue
            nd,qs,l=choose3(inv,act[hour],locked,p[hour],loc[k],dist,speed,factor,handling,limit-tick,pen,buf,min(peak,offpeak),extra,lo,hi,radius,cap)
            if l>0:
                serial+=1;routeid[k]=serial;lens[k]=l;ptr[k]=0;used[k]=True;fr=loc[k];t=tick
                if l==3:multi+=1
                for h in range(l):
                    i=nd[h];q=qs[h];assert not locked[i];locked[i]=True;nodes[k,h]=i;qty[k,h]=q;starts[k,h]=t
                    d=travel(dist[fr,i],speed,factor);s=max(1,int(np.ceil(abs(q)*handling/5-1e-10)));t+=d+s;due[k,h]=t;m[8]+=dist[fr,i]*factor;m[9]+=d*5;m[10]+=s*5;m[16]+=(d+s)*5;fr=i
                busy[k]=t;assert t+travel(dist[fr,n],min(peak,offpeak),factor)<=limit
            elif loc[k]!=n and limit-tick<=travel(dist[loc[k],n],min(peak,offpeak),factor)+1:
                d=travel(dist[loc[k],n],speed,factor);assert tick+d<=limit
                serial+=1;routeid[k]=serial;lens[k]=1;ptr[k]=0;nodes[k,0]=n;qty[k,0]=0;starts[k,0]=tick;due[k,0]=tick+d;busy[k]=tick+d
                m[8]+=dist[loc[k],n]*factor;m[9]+=d*5;m[16]+=d*5
        rent=0;ret=0;unmet=0;unmatched=0
        # Event order is evaluated globally within each synthetic 5-minute bin.
        # The pool represents non-station/non-truck stock, not linked individual journeys.
        for event in range(2):
            isrent=(event==order)
            for jj in range(n):
                i=(jj+tick*37)%n
                if not act[hour,i]:continue
                aa=a[hour,i,0];bb=a[hour,i,1];o=(i*7+hour*5)%12;v=(i*5+hour*7+3)%12
                if isrent:
                    r=((sub+1)*aa+o)//12-(sub*aa+o)//12
                    served=min(inv[i],r);inv[i]-=served;pool+=served;rent+=r;unmet+=r-served
                else:
                    t=((sub+1)*bb+v)//12-(sub*bb+v)//12
                    served=min(pool,t);pool-=served;inv[i]+=served;ret+=t;unmatched+=t-served
        if sub==11:
            for i in range(n):
                if act[hour,i]:
                    m[3]+=max(inv[i]-7,0);m[4]+=max(2-inv[i],0);m[5]+=max(inv[i]-20,0);m[6]+=inv[i]==0; m[19]+=max(inv[i]-hi,0);m[20]+=max(lo-inv[i],0)
        assert inv.sum()+cargo.sum()+pool==total and pool>=0
        m[0]+=rent;m[1]+=ret;m[2]+=unmet;m[17]+=unmatched;assert inv.min()>=0
    m[13]=used.sum();m[15]=inv.sum();m[18]=pool;assert m[15]+pool==total
    return m,logs[:lc],multi,multi_moved
