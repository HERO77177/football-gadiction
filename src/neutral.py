# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Check of one display choice: on neutral ground the app averages A-v-B and B-v-A so the order typed does not matter. Same locked test years."""
from wf import *; import pickle
x,P,lin,allf=pickle.load(open(f'{CACHE}/test_intl.pkl','rb')); Y=x.date.dt.year.values; y=outcome(x); s=x[(Y>=2018)&(x.neutral==1)]; w=s.copy()
flip=[c for c in set(lin+allf) if c in('le','gd','h2h','lexp') or c[:2]=='d_' or (c[:3] in('pl_','ec1') and c!='pl_miss')]; w[flip]=-w[flip]; from test import json as _; W={int(k):v for k,v in json.load(open('../out/test_intl.json'))['weights'].items()}; A=[];B=[];yy=[]
for T in range(2018,2027):
    a=Y<T; b=s.date.dt.year.values==T; m,sd,c=fitlr(x[lin].values[a].astype(float),y[a]); g=lgb.LGBMClassifier(objective='multiclass',n_estimators=220,learning_rate=.03,num_leaves=8,min_child_samples=150,reg_lambda=20,colsample_bytree=.5,subsample=.7,subsample_freq=1,verbose=-1,n_jobs=2,random_state=0).fit(x[allf][a].astype(float),y[a]); k=np.r_[.53,.505,-.053,-.04]
    f=lambda q:soft(k[0]*np.log(c.predict_proba((q[lin].values.astype(float)-m)/sd))+k[1]*np.log(g.predict_proba(q[allf].astype(float)))+np.r_[k[2],k[3],0]); p=f(s[b]); r=f(w[b])[:,::-1]; A.append(p); B.append((p+r)/2); yy.append(y[(Y>=2018)&(x.neutral==1).values][b])
A,B,yy=map(np.concatenate,(A,B,yy)); r=dict(n=len(yy),as_listed=round(float(ll(A,yy).mean()),4),averaged=round(float(ll(B,yy).mean()),4)); json.dump(r,open('../out/neutral.json','w')); print(r)
