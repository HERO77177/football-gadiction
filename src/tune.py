# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Rating speeds, chosen on seasons before the development period (nationals 1998-2005, clubs 2005-2009)."""
import sys,time,numpy as np,pandas as pd
from ratings import *; from sklearn.linear_model import LogisticRegression; from joblib import Parallel,delayed
def y(d): return np.where(d.hg>d.ag,0,np.where(d.hg==d.ag,1,2))
def ll(d,f,a,b):
    X=f(d); m=(d.date.dt.year<a).values; t=((d.date.dt.year>=a)&(d.date.dt.year<=b)).values; Y=y(d); s=X[m].std(0); c=LogisticRegression(C=1,max_iter=500).fit(X[m]/s,Y[m]); p=c.predict_proba(X[t]/s); return -np.log(p[np.arange(t.sum()),Y[t]]).mean()
fe=lambda d:np.c_[np.log(d.eh/(1-d.eh)),np.abs(np.log(d.eh/(1-d.eh)))]
fg=lambda d:np.c_[np.log(d.lh),np.log(d.la)]; fs=lambda d:np.c_[np.log(d.slh),np.log(d.sla)]
def one(club,P):
    d=(load_clubs() if club else load_intl()); a,b=(2005,2009) if club else (1998,2005); d=d[d.date.dt.year<=b].reset_index(drop=True); x=build(d,{**P,'from':2002 if club else 1985},club)
    if club: x=x[x.lg.isin(['E0','E1','E2','E3','SP1','D1','I1','F1','SC0'])]
    return [round(ll(x,f,a,b),5) for f in((fe,fg,fs) if club else (fe,fg))]
for club,base,G in((0,PI,[dict(K=k) for k in(25,40,60)]+[dict(eta=e) for e in(.02,.03,.045,.065)]+[dict(hadv=h) for h in(60,100)]+[dict(fast=0)]),(1,PC,[dict(K=k) for k in(10,16,24)]+[dict(eta=e) for e in(.01,.016,.025,.035)]+[dict(etas=e) for e in(.002,.004,.006,.01)]+[dict(fast=0)])):
    R=Parallel(2)(delayed(one)(club,{**base,**g}) for g in G)
    for g,r in zip(G,R): print('club' if club else 'intl',g,r,flush=True)
