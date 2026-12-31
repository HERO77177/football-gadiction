# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Goals side: recalibrated expected goals, Dixon-Coles rho fitted on the past, and 1X2 regions scaled to the engine's probabilities."""
from wf import *; import pickle
from sklearn.linear_model import PoissonRegressor
from scipy.special import gammaln
def gfit(x):
    a,b=np.log(x.lh.values),np.log(x.la.values); X=np.r_[np.c_[a,b],np.c_[b,a]]; return PoissonRegressor(alpha=0,max_iter=500).fit(X,np.r_[x.hg,x.ag])
def lam(m,x): a,b=np.log(x.lh.values),np.log(x.la.values); return np.clip(m.predict(np.c_[a,b]),.1,8),np.clip(m.predict(np.c_[b,a]),.1,8)
def mats(l1,l2,rho,p=None,n=11):
    k=np.arange(n); f=lambda l:np.exp(k*np.log(l)[:,None]-l[:,None]-gammaln(k+1)); M=f(l1)[:,:,None]*f(l2)[:,None,:]
    M[:,0,0]*=1-rho*l1*l2; M[:,0,1]*=1+rho*l1; M[:,1,0]*=1+rho*l2; M[:,1,1]*=1-rho; M=np.clip(M,1e-12,None); M/=M.sum((1,2),keepdims=True)
    if p is not None:
        i,j=np.indices((n,n))
        for c,q in enumerate((i>j,i==j,i<j)): M[:,q]*=(p[:,c]/M[:,q].sum(1))[:,None]
    return M
def rhofit(l1,l2,h,a):
    m=(h<=1)&(a<=1); t=lambda r:np.where((h==0)&(a==0),1-r*l1*l2,np.where((h==0)&(a==1),1+r*l1,np.where((h==1)&(a==0),1+r*l2,1-r)))[m]; g=np.linspace(-.12,.05,35); return float(g[np.argmax([np.log(np.clip(t(r),1e-6,None)).sum() for r in g])])
if __name__=='__main__':
    R={}
    for n in('intl','club'):
        x,P,_,_=pickle.load(open(f'{CACHE}/test_{n}.pkl','rb')); T0=CFG[n]['test'][0]; Y=x.date.dt.year; tr=x[(Y<T0)&(Y>=T0-15)]; te=x[Y>=T0]; m=gfit(tr); rho=rhofit(*lam(m,tr),tr.hg.values,tr.ag.values); l1,l2=lam(m,te); M=mats(l1,l2,rho,P['v6 engine'][(Y>=T0).values]); i,j=np.indices((11,11)); h,a=te.hg.astype(int).values.clip(max=10),te.ag.astype(int).values.clip(max=10)
        o=M[:,(i+j)>2].sum(1); b=M[:,(i>0)&(j>0)].sum(1); yo=(h+a>2)*1.; yb=((h>0)&(a>0))*1.; top=M.reshape(len(M),-1).argsort(1)[:,::-1]; act=h*11+a; q=lambda p,y:[(round(float(p[z].mean()),3),round(float(y[z].mean()),3)) for z in np.array_split(np.argsort(p),5)]
        R[n]=dict(rho=rho,over25=dict(brier=round(float(((o-yo)**2).mean()),4),base=round(float(((tr.hg+tr.ag>2).mean()-yo).__pow__(2).mean()),4),quintiles_said_happened=q(o,yo)),btts=dict(brier=round(float(((b-yb)**2).mean()),4),base=round(float((((tr.hg>0)&(tr.ag>0)).mean()-yb).__pow__(2).mean()),4),quintiles_said_happened=q(b,yb)),exact_score_top1=round(float((top[:,0]==act).mean()),3),exact_score_said=round(float(np.sort(M.reshape(len(M),-1))[:,-1].mean()),3),in_top3=round(float((top[:,:3]==act[:,None]).any(1).mean()),3),in_top5=round(float((top[:,:5]==act[:,None]).any(1).mean()),3))
        if n=='intl':
            s=pd.read_csv(f'{CACHE}/shootouts.csv'); z=x.assign(ds=x.date.dt.strftime('%Y-%m-%d')).merge(s,left_on=['ds','h','a'],right_on=['date','home_team','away_team']); w=(z.winner==z.h)*1; fav=np.where(z.h_elo>=z.a_elo,w,1-w); c=LogisticRegression(C=1e3,fit_intercept=False).fit(((z.h_elo-z.a_elo)/400).values[:,None],w); R['shootouts']=dict(n=len(z),higher_rated_won=round(float(fav.mean()),3),slope_per_400=round(float(c.coef_[0,0]),3)); print(z[(z.h=='Netherlands')&(z.a=='Morocco')][['ds','winner']].to_string())
    json.dump(R,open('../out/goals.json','w'),indent=1); print(json.dumps(R))
