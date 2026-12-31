# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
from wf import *
name,gmd=sys.argv[1:3]; x,core,F,c=data(name,gmd); yrs=range(c['y0'],c['dev'][1]+1); Y=x.date.dt.year; dv=Y.between(*c['dev']).values; d=x[dv]; y=outcome(d); base=lr(x,core,yrs); b0=base[dv]
allf=core+[f for k,v in F.items() if 'DIAG' not in k and 'calendar' not in k for f in v]
def rec(k,p):
    p=p[dv]; df=ll(p,y)-ll(b0,y); lo,hi=boot(df,d.date); bl=[float(df[d.date.dt.year.between(*b).values].mean()) for b in c['blocks']]; dr=float((rps(p,y)-rps(b0,y)).mean()); ok=hi<0 and sum(q<0 for q in bl)>=3 and dr<=0
    return dict(data=name,candidate=k,logloss_change=round(float(df.mean()),5),lo=round(float(lo),5),hi=round(float(hi),5),blocks_better=sum(q<0 for q in bl),rps_change=round(dr,5),passes=ok)
jobs={k:(lambda v=v:lr(x,core+v,yrs)) for k,v in F.items()}
for h in(8,16): jobs[f'recency weighting, half-life {h}y']=lambda h=h:lr(x,core,yrs,hl=h)
jobs['training window: last 10 years only']=lambda:lr(x,core,yrs,win=10)
jobs['gradient-boosted trees on every feature, alone']=lambda:gb(x,allf,yrs)
jobs['stack: core + trees (Psychohistory past-only blend)']=lambda:stack([base,gb(x,allf,yrs)],x,yrs)[0]
jobs['stack: core + trees on core features only']=lambda:stack([base,gb(x,core,yrs)],x,yrs)[0]
R=[rec(k,f()) for k,f in jobs.items()]; r=pd.DataFrame(R); r.to_csv(f'../out/changelog_{name}.csv',index=False); pd.set_option('display.width',250,'display.max_colwidth',85); print('base',summ(b0,d)); print(r.drop(columns='data').to_string())
