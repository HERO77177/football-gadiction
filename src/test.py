# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
from wf import *; from old_engine import run_old; import pickle
ADOPT=dict(intl=['team life cycle (rating against its own 1, 2, 4, 8-year past and peak)','country size and wealth'],club=['short-term form (30-day decay, streak, last 10)','over/under-performance of rating, last 10','team life cycle (rating against its own 1, 2, 4, 8-year past and peak)','shots-on-target ratings (xG stand-in)','ClubElo ratings (include cups and Europe)'])
def feats(name,core,F): return core+[f for k in ADOPT[name] for f in F[k]], core+[f for k,v in F.items() if 'DIAG' not in k and 'calendar' not in k for f in v]
if __name__=='__main__':
    name,gmd=sys.argv[1:3]; x,core,F,c=data(name,gmd); x['orig']=0; raw=load_clubs() if c['club'] else load_intl(); 
    x['orig']=raw.index[raw.date.dt.year>=c['frm']]
    assert (raw.loc[x.orig,'h'].values==x.h.values).all() and (raw.loc[x.orig,'hg'].values==x.hg.values).all()
    lin,allf=feats(name,core,F); yrs=range(c['y0'],c['test'][1]+1); y=outcome(x); Y=x.date.dt.year.values
    A=lr(x,lin,yrs); B=gb(x,allf,yrs); N,W=stack([A,B],x,yrs); P={'v6 engine':N,'rating core only':lr(x,core,yrs),'Elo rating only':lr(x,['le','ale']+([] if c['club'] else ['home']),yrs)}
    br=np.full((len(x),3),np.nan)
    for T in yrs: a=Y<T; br[Y==T]=np.bincount(y[a],minlength=3)/a.sum()
    P['always the average result']=br; t=((Y>=c['test'][0])).copy()
    if c['club']: r=np.random.default_rng(0); s=np.sort(r.choice(np.where(t)[0],12000,replace=False))
    else: s=np.where(t)[0]
    ix,o,v=run_old(raw,x,c['club'],None,s); 
    for k,z in(('engine.py (your earlier files)',o),('v5.1 app (my last version)',v)): q=np.full((len(x),3),np.nan); q[ix]=z; P[k]=q
    d=x[t]; R={'test':[c['test'][0],str(d.date.max().date())],'models':{},'diff_vs_v6':{},'weights':{str(k):W[k] for k in list(W)[-3:]}}
    for k,p in P.items():
        g=t&~np.isnan(p[:,0]); R['models'][k]=summ(p[g],x[g])
        if k!='v6 engine': df=ll(N[g],y[g])-ll(p[g],y[g]); R['diff_vs_v6'][k]=dict(n=int(g.sum()),change=round(float(df.mean()),4),ci=[round(float(q),4) for q in boot(df,x.date[g])],v6_logloss_same_matches=round(float(ll(N[g],y[g]).mean()),4),v6_accuracy_same_matches=round(float((N[g].argmax(1)==y[g]).mean()),4))
    pk=N.max(1); R['by_confidence']=[dict(band=f'{int(a*100)}-{int(b*100)}%',n=int(m.sum()),said=round(float(pk[m].mean()),3),happened=round(float((N[m].argmax(1)==y[m]).mean()),3)) for a,b in((.33,.4),(.4,.5),(.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.01)) for m in[t&(pk>=a)&(pk<b)] if m.sum()>20]
    pickle.dump((x,P,lin,allf),open(f'{CACHE}/test_{name}.pkl','wb')); json.dump(R,open(f'../out/test_{name}.json','w'),indent=1); print(json.dumps(R,indent=1))
