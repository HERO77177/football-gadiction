# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Sequential match features. Every value for a match uses only matches on EARLIER DATES (same-day results are held back)."""
import numpy as np, pandas as pd, math, os
from collections import defaultdict, deque
CACHE=os.environ.get('QA_DATA','../../cache')
REANCHOR=float(os.environ.get('REANCHOR') or 0)   # when a club changes division, pull its rating this far toward the new division's baseline. Tested at 0.35: better on every slice, but every week-blocked interval straddled zero, so it stays off until the evidence is bigger
SHRINK=float(os.environ.get('SHRINK') or 0)   # at the start of a new season, pull a club's rating this far toward its division baseline: squad turnover is invisible over the summer. Tested at 0.15: better on every slice, but every week-blocked interval straddled zero, so it stays off until the evidence is bigger
ELO_K={'wc':60,'cont':50,'qual':40,'other':30,'fr':20}
def kind(t):
    if t=='Friendly': return 'fr'
    q='qualif' in t.lower()
    if t.startswith('FIFA World Cup'): return 'qual' if q else 'wc'
    if any(k in t for k in('UEFA Euro','Copa Am','African Cup of Nations','AFC Asian Cup','Gold Cup','Confederations Cup','Oceania Nations')): return 'qual' if q else 'cont'
    if 'Nations League' in t: return 'qual'
    return 'other'
def load_intl():
    d=pd.read_csv(f'{CACHE}/intl.csv').dropna(subset=['home_score','away_score']); d['date']=pd.to_datetime(d.date)
    d=d.rename(columns=dict(home_team='h',away_team='a',home_score='hg',away_score='ag')); d['neutral']=d.neutral.astype(str).str.upper().eq('TRUE').astype(int); d['kind']=d.tournament.map(kind); d['lg']='INT'
    return d[d.date>='1950-01-01'].sort_values('date',kind='stable').reset_index(drop=True)
TIER={'E0':0,'E1':1,'E2':2,'E3':3,'EC':4,'SC0':0,'SC1':1,'SC2':2,'SC3':3,'D1':0,'D2':1,'I1':0,'I2':1,'SP1':0,'SP2':1,'F1':0,'F2':1,'N1':0,'B1':0,'P1':0,'T1':0,'G1':0}
def load_clubs():
    d=pd.read_csv(f'{CACHE}/Matches.csv',low_memory=False); d=d[d.Division.isin(TIER)].dropna(subset=['FTHome','FTAway']); d['date']=pd.to_datetime(d.MatchDate)
    d=d.rename(columns=dict(Division='lg',HomeTeam='h',AwayTeam='a',FTHome='hg',FTAway='ag',HomeTarget='hs',AwayTarget='as_',HomeElo='che',AwayElo='cae')); d['neutral']=0; d['kind']='lg'
    d['cty']=d.lg.str.replace(r'\d|C$','',regex=True); d['h']=d.cty+'|'+d.h.astype(str); d['a']=d.cty+'|'+d.a.astype(str)
    return d.sort_values('date',kind='stable').reset_index(drop=True)
class Team:
    __slots__=('elo','a','d','sa','sd','n','last','rec','eh','ms','lastbad','lastbig','ns')
    def __init__(s,elo,off):
        s.elo=elo; s.a=off; s.d=off; s.sa=off*.8; s.sd=off*.8; s.n=0; s.ns=0; s.last=None; s.rec=deque(maxlen=60); s.eh=[]; s.ms={8:elo}; s.lastbad=None; s.lastbig=None
def build(d,P,club=False,state=False):
    T={}; H2H=defaultdict(lambda:deque(maxlen=10)); mu=defaultdict(lambda:math.log(1.32)); ha=defaultdict(lambda:.25); smu=defaultdict(lambda:math.log(4.4)); sha=defaultdict(lambda:.2); out=[]
    LASTLG={}; LASTSEASON={}
    def season_of(day): return day.year if day.month>=7 else day.year-1
    def summer(k,lg,day):
        s=season_of(day)
        if SHRINK>0 and club and k in T and LASTSEASON.get(k) is not None and LASTSEASON[k]!=s:
            t=T[k]; base=1500-120*TIER.get(lg,0); off=-.18*TIER.get(lg,0)
            t.elo+=SHRINK*(base-t.elo); t.a+=SHRINK*(off-t.a); t.d+=SHRINK*(off-t.d)
        LASTSEASON[k]=s
    def tm(k,lg):
        if k not in T:
            t=TIER.get(lg,0) if club else 1; T[k]=Team(1500-120*t if club else 1400,(-.18*t if club else -.35))
        elif club and REANCHOR>0 and LASTLG.get(k)!=lg:
            t=T[k]; base=1500-120*TIER.get(lg,0); off=-.18*TIER.get(lg,0)
            t.elo+=REANCHOR*(base-t.elo); t.a+=REANCHOR*(off-t.a); t.d+=REANCHOR*(off-t.d)
        LASTLG[k]=lg
        return T[k]
    def feats(t,day):
        f={}; r=t.rec
        f['elo']=t.elo; f['a']=t.a; f['d']=t.d; f['sa']=t.sa; f['sd']=t.sd; f['n']=min(t.n,200); f['rest']=min((day-t.last).days,60) if t.last is not None else 60
        num=den=xd=xw=0; m30=0; k10=0; p10=0; res=0; up=0
        for i,(dt,pt,gf,ga,ex,rs) in enumerate(reversed(r)):
            ago=(day-dt).days
            if ago>1100: break
            w=math.exp(-ago/30); num+=pt*w; den+=3*w; w2=math.exp(-ago/45); xd+=(gf-ga)*w2; xw+=w2
            if ago<=30: m30+=1
            if k10<10: k10+=1; p10+=pt; res+=rs
        f['form']=num/den if den>1e-9 else .4; f['gd45']=xd/xw if xw>1e-9 else 0.; f['m30']=m30; f['p10']=p10/max(k10,1); f['over10']=res/max(k10,1)
        s=0
        for x in reversed(r):
            if x[1]==3 and s>=0: s+=1
            elif x[1]==0 and s<=0: s-=1
            else: break
        f['streak']=max(-6,min(6,s))
        f['membad']=math.exp(-(day-t.lastbad).days/240) if t.lastbad is not None else 0.; f['membig']=math.exp(-(day-t.lastbig).days/240) if t.lastbig is not None else 0.
        # long life-cycle: rating now against its own past
        e=t.eh; 
        def back(days):
            lo,hi=0,len(e)
            tgt=day.toordinal()-days
            while lo<hi:
                m=(lo+hi)//2
                if e[m][0]<=tgt: lo=m+1
                else: hi=m
            return e[lo-1][1] if lo else (e[0][1] if e else t.elo)
        f['e1']=t.elo-back(365); f['e2']=t.elo-back(730); f['e4']=t.elo-back(1461); f['e8']=t.elo-back(2922); pk=max((v for q,v in e[-400:]),default=t.elo); f['offpeak']=t.elo-pk
        return f
    K=P['K']; eta=P['eta']; pend=[]; cur=None
    def flush():
        for (h,a,hg,ag,neu,kd,lg,day,hs,as_,lh,la,slh,sla,eh) in pend:
            A,B=T[h],T[a]; gd=abs(hg-ag); g=1 if gd<=1 else 1.5 if gd==2 else (11+gd)/8
            k=K*(ELO_K[kd]/40 if not club else 1)*(1+P['fast']*math.exp(-min(A.n,B.n)/15)); s=1. if hg>ag else .5 if hg==ag else 0.
            dl=k*g*(s-eh); A.elo+=dl; B.elo-=dl
            w=(.6 if kd=='fr' else 1.); ea=eta*w*(1+4*math.exp(-A.n/12)); eb=eta*w*(1+4*math.exp(-B.n/12)); cg=min(hg,6); ca=min(ag,6)
            A.a+=ea*(cg-lh); B.d-=eb*(cg-lh); B.a+=eb*(ca-la); A.d-=ea*(ca-la)
            mu[lg]+=.002*((cg-lh)+(ca-la)); 
            if not neu: ha[lg]+=.0015*((cg-lh)-(ca-la))
            if hs==hs and as_==as_:
                es=P['etas']; ka=es*(1+4*math.exp(-A.ns/12)); kb=es*(1+4*math.exp(-B.ns/12))
                A.sa+=ka*(hs-slh); B.sd-=kb*(hs-slh); B.sa+=kb*(as_-sla); A.sd-=ka*(as_-sla); smu[lg]+=.0008*((hs-slh)+(as_-sla)); sha[lg]+=.0006*((hs-slh)-(as_-sla)); A.ns+=1; B.ns+=1
            for t,gf,ga,pt,rs in((A,hg,ag,3*(hg>ag)+(hg==ag),s-eh),(B,ag,hg,3*(ag>hg)+(hg==ag),eh-s)):
                t.rec.append((day,pt,gf,ga,0,rs)); t.n+=1; t.last=day; t.eh.append((day.toordinal(),t.elo))
                if ga-gf>=2: t.lastbad=day
                if gf-ga>=2: t.lastbig=day
            H2H[(min(h,a),max(h,a))].append((day,h,hg,ag))
        pend.clear()
    col=['h','a','hg','ag','neutral','kind','lg','date']+(['hs','as_'] if club else [])
    for i,row in enumerate(d[col].itertuples(index=False,name=None)):
        h,a,hg,ag,neu,kd,lg,day=row[:8]; hs,as_=(row[8],row[9]) if club else (math.nan,math.nan)
        if day!=cur: flush(); cur=day
        summer(h,lg,day); summer(a,lg,day); A,B=tm(h,lg),tm(a,lg); H=0. if neu else 1.
        eh=1/(1+10**((B.elo-A.elo-P['hadv']*H)/400)); lh=math.exp(max(-3,min(1.9,mu[lg]+ha[lg]*H/2+A.a-B.d))); la=math.exp(max(-3,min(1.9,mu[lg]-ha[lg]*H/2+B.a-A.d)))
        slh=math.exp(max(-1,min(3,smu[lg]+sha[lg]/2+A.sa-B.sd))); sla=math.exp(max(-1,min(3,smu[lg]-sha[lg]/2+B.sa-A.sd)))
        if day.year>=P['from']:
            fa,fb=feats(A,day),feats(B,day); o={'i':i,'eh':eh,'lh':lh,'la':la,'slh':slh,'sla':sla}
            for k_ in fa: o['h_'+k_]=fa[k_]; o['a_'+k_]=fb[k_]
            q=[x for x in H2H[(min(h,a),max(h,a))] if (day-x[0]).days<3650]; z=[(x[2]-x[3]) if x[1]==h else (x[3]-x[2]) for x in q]; o['h2h']=float(np.clip(z,-3,3).sum()/(len(z)+3)) if z else 0.; o['h2hn']=len(z)
            out.append(o)
        pend.append((h,a,hg,ag,neu,kd,lg,day,hs,as_,lh,la,slh,sla,eh))
    flush(); F=pd.DataFrame(out).set_index('i')
    if state: return d.join(F,how='inner'),T,dict(mu=dict(mu),ha=dict(ha),smu=dict(smu),sha=dict(sha)),feats
    return d.join(F,how='inner')
PI=dict(K=40,eta=.045,etas=.0,hadv=80,fast=1.0); PC=dict(K=16,eta=.018,etas=.005,hadv=60,fast=1.0)   # from tune.py
