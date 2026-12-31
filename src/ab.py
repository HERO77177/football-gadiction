# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Paired comparison of two arms of the club model.

Two runs of test.py under different settings give two sets of walk-forward
predictions over the same matches. This scores them against each other match by
match, so the difference carries a week-blocked interval instead of two rounded
headline numbers being compared by eye. A measurement tool: nothing here is
published on the page.

Usage: ARM_A=../cache/arm_a.pkl ARM_B=../cache/arm_b.pkl python3 ab.py
"""
from wf import *
import pickle, os

CUT='2026-09-03'


def load(path):
    x,P,_,_=pickle.load(open(path,'rb')); return x,P['v6 engine']


def main():
    xa,pa=load(os.environ.get('ARM_A','../cache/arm_a.pkl')); xb,pb=load(os.environ.get('ARM_B','../cache/arm_b.pkl'))
    if len(xa)!=len(xb): raise SystemExit('the two arms saw different numbers of matches: %d and %d'%(len(xa),len(xb)))
    y=outcome(xa); Y=xa.date.dt.year.values; t=Y>=2019
    o=xa[['OddHome','OddDraw','OddAway']].values.astype(float); ok=(o>1).all(1)&~np.isnan(o).any(1)
    new=(xa.date>pd.Timestamp(CUT)).values
    start=pd.to_datetime(np.where(xa.date.dt.month>=7,xa.date.dt.year,xa.date.dt.year-1).astype(str)+'-08-01')
    early=((xa.date-start).dt.days<=42).values
    S={'every match in the test window':t,'matches that carry odds (the public set)':t&ok,'matches the fill added':new,'first six weeks of a season':t&early}
    R={'window':[int(xa.date[Y>=2019].min().year),str(xa.date.max().date())],'arm_a':os.environ.get('ARM_A_LABEL','A'),'arm_b':os.environ.get('ARM_B_LABEL','B'),'slices':{}}
    for name,m in S.items():
        g=m&~np.isnan(pa[:,0])&~np.isnan(pb[:,0])
        if g.sum()<50: continue
        d=ll(pa[g],y[g])-ll(pb[g],y[g]); ci=[round(float(z),5) for z in boot(d,xa.date[g])]
        R['slices'][name]=dict(n=int(g.sum()),diff=round(float(d.mean()),5),ci=ci,a=summ(pa[g],xa[g]),b=summ(pb[g],xa[g]))
        z=R['slices'][name]
        print('AB | %s | n %d | A logloss %s rps %s acc %s | B logloss %s rps %s acc %s | A-B logloss %+.5f (95%% %s) %s'
              % (name,z['n'],z['a']['logloss'],z['a']['rps'],z['a']['accuracy'],z['b']['logloss'],z['b']['rps'],z['b']['accuracy'],z['diff'],ci,
                 'excludes zero' if (ci[0]>0 or ci[1]<0) else 'straddles zero'))
    json.dump(R,open('../out/ab.json','w'),indent=1)


if __name__=='__main__': main()
