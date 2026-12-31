# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
from wf import *
for n in('intl','club'):
    c=CFG[n]; d=load_clubs() if c['club'] else load_intl(); cut=pd.Timestamp('2016-10-15'); P={**c['P'],'from':2015}; a=build(d,P,c['club']); e=d.copy(); m=(e.date>=cut); r=np.random.default_rng(0)
    for k in('hg','ag'): e.loc[m,k]=r.integers(0,8,m.sum())
    if c['club']:
        for k in('hs','as_'): e.loc[m,k]=r.integers(0,15,m.sum())
    b=build(e,P,c['club']); q=(a.date<=cut).values; f=[k for k in a if k[:2] in('h_','a_') or k in('eh','lh','la','slh','sla','h2h')]; print(n,'rows up to cut',q.sum(),'max change before/at cut',float(np.nanmax(np.abs(a.loc[q,f].astype(float).values-b.loc[q,f].astype(float).values))),'| changed after cut:',float(np.nanmax(np.abs(a.loc[~q,f].astype(float).values-b.loc[~q,f].astype(float).values)))>0)
m=load_clubs(); e=pd.read_csv(f'{CACHE}/EloRatings.csv',parse_dates=['date']) if os.path.exists(f'{CACHE}/EloRatings.csv') else None
if e is not None:
    q=m[m.lg.eq('E0')&(m.date.dt.year==2023)][['date','h','che']].copy(); q['club']=q.h.str.split('|').str[1].astype(str); q['club']=q.club.astype('object'); e['club']=e.club.astype('object'); z=pd.merge_asof(q.sort_values('date'),e.sort_values('date')[['date','club','elo']].rename(columns={'date':'sd'}),left_on='date',right_on='sd',by='club'); print('ClubElo column equals the last snapshot dated on or before the match:',float((z.che-z.elo).abs().lt(.01).mean()),'snapshot same day share',float((z.sd==z.date).mean()))
