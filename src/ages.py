# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Extra player-cycle check with true ages: men's World Cup squads 1950-2022, leave-one-tournament-out."""
from wf import *
import re
D=sys.argv[1]; p=pd.read_csv(D+'/wc_players.csv').set_index('player_id'); s=pd.read_csv(D+'/wc_squads.csv'); s=s[s.tournament_name.str.contains("Men's")]; s['yr']=s.tournament_name.str[:4].astype(int); s['age']=s.yr+.45-pd.to_datetime(s.player_id.map(p.birth_date),errors='coerce').map(lambda t:t.year+t.dayofyear/365.25)
s['peak']=(s.age.between(24,29))*1.; s['old']=(s.age>=31)*1.; A=s.groupby(['yr','team_name'])[['age','peak','old']].mean()
x=build(load_intl(),{**PI,'from':1954}); x=x[x.tournament=='FIFA World Cup'].copy(); x['yr']=x.date.dt.year; x['le']=np.log(x.eh/(1-x.eh)); x['ale']=x['le'].abs(); x['gd']=np.log(x.lh/x.la); f=lambda r,t:A.loc[(r.yr,r[t])].values if (r.yr,r[t]) in A.index else [np.nan]*3
H=np.array([f(r,'h') for _,r in x.iterrows()]); B=np.array([f(r,'a') for _,r in x.iterrows()]); x[['dage','dpeak','dold']]=H-B; x=x.dropna(subset=['dage']); y=outcome(x)
def loo(F):
    P=np.zeros((len(x),3))
    for t in x.yr.unique(): a=(x.yr!=t).values; m,s_,c=fitlr(x[F].values[a],y[a],.05); P[~a]=c.predict_proba((x[F].values[~a]-m)/s_)
    return P
b=loo(['le','ale','gd']); q=loo(['le','ale','gd','dage','dpeak','dold']); d=ll(q,y)-ll(b,y); print(len(x),'base',ll(b,y).mean().round(4),'with ages',ll(q,y).mean().round(4),'change 95%',boot(d,x.date).round(4))
