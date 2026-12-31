# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Every club match scored, without the bookmaker filter.

market.py can only score the matches that carry odds, and the odds feed stops in
September 2026. Every match added since then is therefore invisible to the public
numbers. This script scores the same walk-forward predictions on all matches in
the test window, on the odds-bearing subset for reference, and on the matches the
fill added. It changes nothing that is published: the page and the README keep the
odds-based figures, which are the honest comparison against the market. This is a
measurement tool, so that a change can be judged instead of asserted.
"""
from wf import *
import pickle

CUT='2026-09-03'   # where the club aggregate stopped before the fill


def diff(a,b,g,d):
    """Paired difference in log loss, a minus b, with a week-blocked interval."""
    q=g&~np.isnan(a[:,0])&~np.isnan(b[:,0])
    if q.sum()<50: return None
    e=ll(a[q],outcome(d[q]))-ll(b[q],outcome(d[q]))
    return dict(n=int(q.sum()),change=round(float(e.mean()),4),ci=[round(float(z),4) for z in boot(e,d.date[q])])


if __name__=='__main__':
    x,P,lin,allf=pickle.load(open(f'{CACHE}/test_club.pkl','rb')); y=outcome(x); Y=x.date.dt.year.values
    o=x[['OddHome','OddDraw','OddAway']].values.astype(float); ok=(o>1).all(1)&~np.isnan(o).any(1)
    new=(x.date>pd.Timestamp(CUT)).values; t=Y>=2019
    start=pd.to_datetime(np.where(x.date.dt.month>=7,x.date.dt.year,x.date.dt.year-1).astype(str)+'-08-01')
    early=((x.date-start).dt.days<=42).values
    S={'every match in the test window':t,
       'matches that carry odds (the public set)':t&ok,
       'matches the fill added':new,
       'first six weeks of a season':t&early}
    R={'window':[int(x.date[Y>=2019].min().year),str(x.date.max().date())],'cut':CUT,'slices':{}}
    for name,m in S.items():
        g=m&~np.isnan(P['v6 engine'][:,0])
        if g.sum()<50: continue
        b={'n':int(g.sum()),'models':{}}
        for k,p in P.items():
            q=g&~np.isnan(p[:,0])
            if q.sum()>=50: b['models'][k]=summ(p[q],x[q])
        b['v6 versus the average-result baseline']=diff(P['v6 engine'],P['always the average result'],g,x)
        b['v6 versus the rating core only']=diff(P['v6 engine'],P['rating core only'],g,x)
        if name=='matches the fill added': b['dates']=[str(x.date[g].min().date()),str(x.date[g].max().date())]
        R['slices'][name]=b
    json.dump(R,open('../out/noodds_club.json','w'),indent=1)
    rows=pd.DataFrame({'i':np.arange(len(x)),'date':x.date.dt.strftime('%Y-%m-%d'),'h':x.h.values,'a':x.a.values,'y':y,
                       'ph':P['v6 engine'][:,0],'pd':P['v6 engine'][:,1],'pa':P['v6 engine'][:,2]})
    rows.to_csv('../out/noodds_rows.csv',index=False)
    for name,b in R['slices'].items():
        v=b['models'].get('v6 engine',{}); a=b['models'].get('always the average result',{}); c=b['models'].get('rating core only',{})
        print('NOODDS | %s | n %d | v6 logloss %s rps %s accuracy %s calib %s | average-result logloss %s | core logloss %s'
              % (name,b['n'],v.get('logloss'),v.get('rps'),v.get('accuracy'),v.get('calib_err'),a.get('logloss'),c.get('logloss')))
        for k,z in b.items():
            if k.startswith('v6 versus') and z: print('NOODDS |   %s: %s (95%% %s) n %d'%(k,z['change'],z['ci'],z['n']))
    print(json.dumps(R,indent=1))
