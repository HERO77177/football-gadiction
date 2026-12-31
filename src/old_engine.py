# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""The earlier engines, fed the same information, for a fair comparison. No xG feed exists in the data: goals (nationals) or 0.3 x shots on target (clubs) stand in."""
from ratings import *
import sys; sys.path.insert(0,os.environ.get('OLD','../old'))
def run_old(d,x,club,years,sample=None):
    from engine import EliteFootballPredictor,TeamSnapshot
    E=EliteFootballPredictor(); hist=defaultdict(lambda:deque(maxlen=5)); eh=defaultdict(lambda:deque(maxlen=6)); idx=set(x[x.date.dt.year.between(*years)].index) if sample is None else set(sample); look=x[['h_elo','a_elo','orig']].set_index('orig'); H=look.h_elo.to_dict(); A=look.a_elo.to_dict(); want=dict(zip(x.orig.loc[list(idx)],idx)); O={};V={}; pend=[];cur=None
    X=(d.hs*.3,d.as_*.3) if club else (d.hg,d.ag); X=[s.fillna(g).values for s,g in zip(X,(d.hg,d.ag))]
    for i,(h,a,hg,ag,n,k,day) in enumerate(d[['h','a','hg','ag','neutral','kind','date']].itertuples(index=False,name=None)):
        if day!=cur:
            for t,r in pend: hist[t].append(r)
            pend=[]; cur=day
        if i in H: eh[h].append((H[i],day)); eh[a].append((A[i],day))
        if i in want:
            S=[]
            for t,e,home in((h,H[i],True),(a,A[i],False)):
                rm=[(p,gf,ga,(day-q).days,w,xf,xa) for q,p,gf,ga,w,xf,xa in hist[t]]
                S.append(TeamSnapshot(name=t,elo=e,recent_matches=rm,elo_history=[(z,(day-q).days) for z,q in eh[t]],days_since_last_match=min(rm[-1][3],30) if rm else 7,is_home=home and not n,is_neutral=bool(n),tournament_importance=1. if k in('wc','cont') else .5))
            f=E.fe.compute_all_features(*S); m,_,_=E.poisson.predict_score_matrix(*S,f); p=[E.poisson.predict_1x2(m),E.elo.predict_1x2(S[0].elo,S[1].elo,bool(n)),E.form.predict_1x2(*S,f)]; w=np.array([.4,.2,.2]); q=sum(a_*b_ for a_,b_ in zip(w/w.sum(),p)); O[want[i]]=q/q.sum()
            V[want[i]]=v51(S,bool(n),E)
        pend+=[(h,(day,3*(hg>ag)+(hg==ag),hg,ag,True,X[0][i],X[1][i])),(a,(day,3*(ag>hg)+(hg==ag),ag,hg,False,X[1][i],X[0][i]))]
    ix=sorted(O); return ix,np.array([O[i] for i in ix]),np.array([V[i] for i in ix])
def v51(S,neu,E):
    """my football-predictor-v5.1.jsx, formula for formula, including its inverted defence term"""
    L=1.45; h,a=S; dec=lambda t,j,hl:(sum(r[j]*math.exp(-r[3]/hl) for r in t.recent_matches)/max(sum(math.exp(-r[3]/hl) for r in t.recent_matches),1e-9)) if t.recent_matches else L
    fi=lambda t:E.fe._form_index(t); hf,af=fi(h),fi(a); aH,aA=dec(h,5,45)/L,dec(a,5,45)/L; dH,dA=L/max(dec(h,6,45),.01),L/max(dec(a,6,45),.01); home=not neu
    fH,fA=[min(max(0,(7-t.days_since_last_match)/7),1) for t in S]; lH=max(L*aH*dA*(1.207 if home else 1)*(1-.15*fH),.2); lA=max(L*aA*dH*(1-.15*fA),.2)
    lH,lA=min(lH,30),min(lA,30); m=np.array([[E.poisson._poisson_pmf(lH,i)*E.poisson._poisson_pmf(lA,j)*E.poisson.dixon_coles_tau(i,j,lH,lA,-.13) for j in range(9)] for i in range(9)]); m=np.clip(m,0,None); m/=m.sum(); po=E.poisson.predict_1x2(m)
    e=1/(1+10**((a.elo-h.elo-(100 if home else 0))/400)); b=.25+.05*math.exp(-abs(h.elo-a.elo)/100); el=np.array([e*(1-b),b,(1-e)*(1-b)])
    hp=(hf*.4+.3)*(1.25 if home else 1)*(1-.2*fH); ap=(af*.4+.3)*(1-.2*fA); t=hp+ap+.5*min(hp,ap); fr=np.array([hp/t,1-hp/t-ap/t,ap/t]); q=.4*po+.3*el+.3*fr; return q/q.sum()
