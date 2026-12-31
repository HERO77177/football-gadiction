# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Player life-cycle and economy features for national teams. Player features use goals scored on earlier dates; economy features use the previous calendar year or older."""
from ratings import *
from bisect import bisect_left
def players(x):
    g=pd.read_csv(f'{CACHE}/goalscorers.csv').dropna(subset=['scorer']); g=g[g.own_goal.astype(str).str.upper()!='TRUE']; g['o']=pd.to_datetime(g.date).map(lambda t:t.toordinal()); g=g.sort_values('o')
    first={}; by=defaultdict(list)
    for o,t,s in zip(g.o,g.team,g.scorer):
        k=(t,s); first.setdefault(k,o); by[t].append((o,s,first[k]))
    key={t:[z[0] for z in v] for t,v in by.items()}
    def f(t,day):
        o=day.toordinal(); v=by.get(t,[]); n=bisect_left(key.get(t,[]),o); r=[z for z in v[:n] if z[0]>o-1461]
        if len(r)<5: return [np.nan]*6
        w=np.array([math.exp(-(o-z[0])/500) for z in r]); st=np.array([(o-z[2])/365.25 for z in r]); W=w.sum(); act={z[1] for z in r if z[0]>o-450}; c=defaultdict(float)
        for z,q in zip(r,w): c[z[1]]+=q
        s=sorted(c.values(),reverse=True); fresh=sum(q for z,q in zip(r,w) if z[2]>o-730)
        return [float((w*st).sum()/W), float((w*np.abs(st-4)).sum()/W), float(sum(q for z,q in zip(r,w) if z[1] in act)/W), s[0]/W, sum(s[:3]), fresh/W]
    N=['stage','stage_dist','core_active','star_share','star3','newblood']; H=np.array([f(t,d) for t,d in zip(x.h,x.date)]); A=np.array([f(t,d) for t,d in zip(x.a,x.date)]); c=[]
    for i,n in enumerate(N): x['pl_'+n]=np.nan_to_num(H[:,i]-A[:,i]); c.append('pl_'+n)
    x['pl_miss']=(np.isnan(H[:,0])|np.isnan(A[:,0]))*1.; return x,c+['pl_miss']
def economy(x,gmd,shift=1):
    import country_converter as coco, logging; logging.disable(50)
    names=sorted(set(x.h)|set(x.a)); iso=dict(zip(names,coco.convert(names,to='ISO3',not_found=None))); iso={k:(v if isinstance(v,str) and len(v)==3 else None) for k,v in iso.items()}
    for n in('England','Scotland','Wales','Northern Ireland'): iso[n]='GBR'
    iso['Yugoslavia']='YUG'
    R=lambda f:pd.read_stata(f'{gmd}/{f}.dta'); g=R('chainlinked_rGDP_USD'); p=R('chainlinked_pop'); p=p[['ISO3','year','pop']] if 'pop' in p else p.set_index(['ISO3','year']).median(axis=1).rename('pop').reset_index()
    i=R('chainlinked_infl'); i=i[['ISO3','year','infl']] if 'infl' in i else i.set_index(['ISO3','year']).median(axis=1).rename('infl').reset_index()
    e=g.merge(p,on=['ISO3','year'],how='outer').merge(i,on=['ISO3','year'],how='outer'); e['year']=e.year.astype(int)
    for c in('BankingCrisis','CurrencyCrisis','SovDebtCrisis'):
        z=R(c); v=[k for k in z if k not in('ISO3','year')]; z['year']=z.year.astype(int); e=e.merge(z.set_index(['ISO3','year'])[v].max(axis=1).rename(c).reset_index(),on=['ISO3','year'],how='left')
    e=e.sort_values(['ISO3','year']).drop_duplicates(['ISO3','year']); G=e.groupby('ISO3'); e['lpc']=np.log(e.rGDP_USD/e['pop']); e['lpop']=np.log(e['pop']); e['g1']=e.groupby('ISO3').lpc.diff(); e['g3']=e.groupby('ISO3').lpc.diff(3)
    e['fall3']=e.groupby('ISO3').g1.transform(lambda s:(s<=-.02).rolling(3,1).max()); e['hinf']=(e.infl>=15)*1.; e['cr']=e[['BankingCrisis','CurrencyCrisis','SovDebtCrisis']].fillna(0).max(axis=1); e['cr3']=e.groupby('ISO3').cr.transform(lambda s:s.rolling(3,1).max())
    for c in('lpc','lpop'): e[c]=e.groupby('ISO3')[c].ffill(limit=5)
    D={(a,b):r for a,b,*r in e[['ISO3','year','lpc','lpop','g1','g3','fall3','hinf','cr3']].itertuples(index=False,name=None)}; nan=[np.nan]*7
    H=np.array([D.get((iso.get(t),d.year-shift),nan) for t,d in zip(x.h,x.date)],float); A=np.array([D.get((iso.get(t),d.year-shift),nan) for t,d in zip(x.a,x.date)],float); N=['lpc','lpop','g1','g3','fall3','hinf','cr3']; pre=f'ec{shift}_'
    for j,n in enumerate(N): x[pre+n]=np.clip(np.nan_to_num(H[:,j]-A[:,j]),-8,8)
    print('economy coverage',round(float((~np.isnan(H[:,0])&~np.isnan(A[:,0])).mean()),3)); return x,[pre+'lpc',pre+'lpop'],[pre+n for n in N[2:]]
