# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
from wf import *; import pickle
x,P,_,_=pickle.load(open(f'{CACHE}/test_intl.pkl','rb')); o=P['engine.py (your earlier files)']; Y=x.date.dt.year.values; y=outcome(x); g=~np.isnan(o[:,0]); bad=g&((o<0).any(1)|(o>1).any(1)); print('engine.py impossible probabilities:',bad.sum(),'of',g.sum(),'min/max',o[g].min().round(2),o[g].max().round(2)); q=np.clip(o,1e-3,None); q/=q.sum(1,keepdims=True); R={'engine_impossible':[int(bad.sum()),int(g.sum()),round(float(o[g].min()),2),round(float(o[g].max()),2)],'engine_repaired':summ(q[g],x[g])}; print('repaired',R['engine_repaired'])
N=P['v6 engine']; S={}
for k,m in {'World Cup 2026':(x.tournament=='FIFA World Cup')&(Y==2026),'World Cup finals 2018-2026':(x.tournament=='FIFA World Cup')&(Y>=2018),'Continental finals 2018-2026':(x.kind=='cont')&(Y>=2018),'Friendlies':(x.kind=='fr')&(Y>=2018),'Qualifiers and Nations League':(x.kind=='qual')&(Y>=2018)}.items(): S[k]={**summ(N[m.values],x[m]),'favourite_expected':round(float(N[m.values].max(1).mean()),3)}
R['slices_intl']=S; print(json.dumps(S,indent=1))
i=x[(x.date=='2026-06-29')|(x.date=='2026-06-30')|(x.date=='2026-07-19')|(x.date=='2026-07-18')]; i=i[i.tournament=='FIFA World Cup']; print(i.assign(pH=N[i.index,0].round(3),pD=N[i.index,1].round(3),pA=N[i.index,2].round(3),v51=[list(np.round(z,2)) for z in P['v5.1 app (my last version)'][i.index]])[['date','h','a','hg','ag','lh','la','pH','pD','pA','v51']].to_string())
x,P,_,_=pickle.load(open(f'{CACHE}/test_club.pkl','rb')); Y=x.date.dt.year.values; y=outcome(x); N=P['v6 engine']; O=x[['OddHome','OddDraw','OddAway']].values.astype(float); M=x[['MaxHome','MaxDraw','MaxAway']].values.astype(float); ok=(O>1).all(1)&~np.isnan(O).any(1); iv=np.where(ok[:,None],1/O,np.nan); mk=iv/iv.sum(1,keepdims=True)
xs=x[ok].reset_index(drop=True); yrs=range(2007,2027); B=np.full((len(x),3),np.nan); b,W=stack([N[ok],mk[ok]],xs,[*range(2008,2027)]); B[ok]=b; c,Wc=stack([mk[ok]],xs,[*range(2008,2027)]); C=np.full((len(x),3),np.nan); C[ok]=c
t=ok&(Y>=2019); mt={k:summ(p[t],x[t]) for k,p in {'v6 engine':N,'Bet365 odds':mk,'v6 + odds blend':B,'odds recalibrated':C}.items()}
for k,(a,b_) in {'v6 minus odds':(N,mk),'blend minus odds':(B,mk),'blend minus recalibrated odds':(B,C)}.items(): df=ll(a[t],y[t])-ll(b_[t],y[t]); mt[k]=[round(float(df.mean()),5)]+[round(float(q),5) for q in boot(df,x.date[t])]
mt['blend weights 2026 (v6, odds)']=W[2026]; R['market']=mt; print(json.dumps(mt,indent=1))
def bets(p,od,m,edge,kelly=False):
    od=np.where(od>1,od,np.nan); ev=p*od-1; ev[~m]=np.nan; ev=np.where(np.isnan(ev),-9,ev); j=ev.argmax(1); r=np.arange(len(p)); s=ev[r,j]>edge; win=(j==y); pr=np.where(win,od[r,j]-1,-1.)[s]; dt=x.date[s]; lo,hi=boot(pr,dt); return dict(bets=int(s.sum()),roi=round(float(pr.mean()),4),ci=[round(float(lo),4),round(float(hi),4)],claimed_edge=round(float(ev[r,j][s].mean()),3))
R['betting']={}
for w,m in(('dev 2010-2018',ok&(Y>=2010)&(Y<=2018)),('test 2019-2026',t)):
    for nm,p in(('v6',N),('blend',B)):
        for on,od in(('Bet365',O),('best of ~17 bookmakers',M)):
            for e in(.0,.05,.10): R['betting'][f'{w} | {nm} | {on} | edge>{int(e*100)}%']=bets(p,od,m,e)
for k,v in R['betting'].items(): print(k,v)
L={'E0':'Premier League','SP1':'La Liga','I1':'Serie A','D1':'Bundesliga','F1':'Ligue 1'}; R['leagues']={L.get(k,k):{**summ(N[(t&(x.lg==k).values)],x[t&(x.lg==k).values]),'odds_logloss':round(float(ll(mk[(t&(x.lg==k).values)],y[(t&(x.lg==k).values)]).mean()),4),'odds_acc':round(float((mk[(t&(x.lg==k).values)].argmax(1)==y[(t&(x.lg==k).values)]).mean()),4)} for k in L}; print(json.dumps(R['leagues'],indent=0))
json.dump(R,open('../out/market.json','w'),indent=1)
