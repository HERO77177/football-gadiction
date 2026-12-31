# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Walk-forward, candidate judging by rules/ADOPT_RULE.md, locked test."""
import sys,json,warnings; warnings.filterwarnings('ignore')
from ratings import *; from extras import *
from sklearn.linear_model import LogisticRegression; import lightgbm as lgb; from joblib import Parallel,delayed; from scipy.optimize import minimize
def outcome(d): return np.where(d.hg>d.ag,0,np.where(d.hg==d.ag,1,2))
def prep(d,club):
    d=d.copy(); d['le']=np.log(d.eh/(1-d.eh)); d['gd']=np.log(d.lh)-np.log(d.la); d['gs']=np.log(d.lh)+np.log(d.la); d['ale']=d['le'].abs(); d['agd']=d['gd'].abs(); d['fr']=(d.kind=='fr')*1.; d['big']=d.kind.isin(['wc','cont'])*1.
    d['home']=1.-d.neutral; core=['le','gd','gs','ale','agd']+([] if club else ['home','fr','big'])
    df=lambda *k:[d.__setitem__('d_'+n,d['h_'+n]-d['a_'+n]) or 'd_'+n for n in k]
    F={}
    F['short-term form (30-day decay, streak, last 10)']=df('form','gd45','p10','streak')
    F['over/under-performance of rating, last 10']=df('over10')
    F['rest days and congestion']=df('m30'); d['d_rest']=(d.h_rest.clip(upper=14)-d.a_rest.clip(upper=14)); F['rest days and congestion']+=['d_rest']
    F['head-to-head record']=['h2h']
    F['Psychohistory memory (decaying shock after heavy wins/losses)']=df('membad','membig')
    F['team life cycle (rating against its own 1, 2, 4, 8-year past and peak)']=df('e1','e2','e4','e8','offpeak')
    t=d.date.dt.year+d.date.dt.dayofyear/365.25; c=[]
    for nm,P in(('k',52),('j',9),('w',4)):
        for q,fn in(('s',np.sin),('c',np.cos)): z=f'cy_{nm}{q}'; d[z]=fn(2*np.pi*t/P); d[z+'x']=d[z]*d['le']; c+=[z,z+'x']
    F['calendar cycles (Kondratiev 52y, Juglar 9y, World Cup 4y)']=c
    d['exper']=np.log1p(np.minimum(d.h_n,d.a_n)); d['lexp']=d['le']*d.exper; F['rating certainty (matches played)']=['exper','lexp']
    if club:
        d['sgd']=np.log(d.slh)-np.log(d.sla); d['sgs']=np.log(d.slh)+np.log(d.sla); F['shots-on-target ratings (xG stand-in)']=['sgd','sgs']
        q=(d.che-d.cae)/400; d['cel']=q.fillna(d['le']/np.log(10)); d['celm']=q.isna()*1.; F['ClubElo ratings (include cups and Europe)']=['cel','celm']
    return d,core,F
def soft(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def fitlr(X,Y,C=.3,w=None): m=X.mean(0); s=X.std(0)+1e-9; c=LogisticRegression(C=C,max_iter=600).fit((X-m)/s,Y,sample_weight=w); return m,s,c
def lr(d,f,yrs,hl=None,win=None,C=.3):
    X=d[f].values.astype(float); y=outcome(d); Y=d.date.dt.year.values; P=np.full((len(d),3),np.nan)
    for T in yrs:
        a=Y<T; a&=(Y>=T-win) if win else True; b=Y==T
        if not b.any(): continue
        w=np.exp2(-(T-Y[a])/hl) if hl else None; m,s,c=fitlr(X[a],y[a],C,w); P[b]=c.predict_proba((X[b]-m)/s)
    return P
def gb(d,f,yrs,seed=0):
    X=d[f].astype(float); y=outcome(d); Y=d.date.dt.year.values; P=np.full((len(d),3),np.nan)
    for T in yrs:
        a=Y<T; b=Y==T
        if b.any(): P[b]=lgb.LGBMClassifier(objective='multiclass',n_estimators=220,learning_rate=.03,num_leaves=8,min_child_samples=150,reg_lambda=20,colsample_bytree=.5,subsample=.7,subsample_freq=1,verbose=-1,n_jobs=1,random_state=seed).fit(X[a],y[a]).predict_proba(X[b])
    return P
def stack(Ps,d,yrs,prior=200.):
    """Psychohistory's past-only log-pool: weights for year T come only from earlier years' out-of-sample forecasts, shrunk to equal weights."""
    y=outcome(d); Y=d.date.dt.year.values; L=[np.log(np.clip(p,1e-5,1)) for p in Ps]; k=len(L); out=np.full((len(d),3),np.nan); eq=np.r_[np.full(k,1/k),0,0]; W={}
    for T in yrs:
        a=(Y<T)&~np.isnan(L[0][:,0]); b=Y==T; w=eq
        z=lambda w,i:sum(w[j]*L[j][i] for j in range(k))+np.r_[w[k],w[k+1],0]
        if a.sum()>1500:
            ia=np.where(a)[0]; f=lambda w:-np.log(soft(z(w,ia))[np.arange(len(ia)),y[ia]]).sum()+prior*((w-eq)**2).sum(); w=minimize(f,eq,method='L-BFGS-B',bounds=[(0,None)]*k+[(None,None)]*2).x
        W[T]=[round(float(q),3) for q in w]; out[b]=soft(z(w,b))
    return out,W
def ll(p,y): return -np.log(np.clip(p[np.arange(len(y)),y],1e-6,1))
def rps(p,y): c=np.cumsum(p,1)[:,:2]; o=np.c_[y<=0,y<=1]; return ((c-o)**2).sum(1)/2
def boot(diff,date,n=2000,seed=1):
    wk=pd.factorize(date.dt.year*100+date.dt.isocalendar().week.astype(int))[0]; s=np.bincount(wk,diff); c=np.bincount(wk); r=np.random.default_rng(seed); i=r.integers(0,len(s),(n,len(s))); return np.percentile(s[i].sum(1)/c[i].sum(1),[2.5,97.5])
def summ(p,d):
    y=outcome(d); t=p.argmax(1); q=pd.qcut(p.max(1),10,duplicates='drop',labels=False); ece=sum((q==k).mean()*abs((t==y)[q==k].mean()-p.max(1)[q==k].mean()) for k in np.unique(q)); return dict(n=len(y),logloss=round(float(ll(p,y).mean()),4),rps=round(float(rps(p,y).mean()),4),accuracy=round(float((t==y).mean()),4),calib_err=round(float(ece),4))
CFG=dict(intl=dict(club=False,P=PI,frm=1980,y0=1998,dev=(2006,2017),blocks=[(2006,2008),(2009,2011),(2012,2014),(2015,2017)],test=(2018,2026)),club=dict(club=True,P=PC,frm=2003,y0=2007,dev=(2010,2018),blocks=[(2010,2012),(2013,2014),(2015,2016),(2017,2018)],test=(2019,2026)))
def data(name,gmd=None):
    c=CFG[name]; d=load_clubs() if c['club'] else load_intl(); x=build(d,{**c['P'],'from':c['frm']},c['club']); x,core,F=prep(x.reset_index(drop=True),c['club'])
    if not c['club']:
        x,p=players(x); F['player life cycles (career stage of scorers, star reliance, new blood)']=p
        x,st,cr=economy(x,gmd); F['country size and wealth']=st; F['financial crisis (growth, income falls, inflation, bank/currency/debt crises)']=cr
        x,st2,cr2=economy(x,gmd,0); F['DIAGNOSTIC: the same crisis data with perfect foresight of the current year']=cr2
    return x,core,F,c
