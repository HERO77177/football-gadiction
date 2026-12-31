# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Fits the frozen model on all data and writes app/data_intl.json and app/data_club.json for the browser. Usage: export.py GMD_DIR"""
from wf import *; from test import feats as pick; import goals, pickle
from sklearn.linear_model import PoissonRegressor
def r(v,n=5): return [r(i,n) for i in v] if isinstance(v,(list,tuple,np.ndarray)) else (None if v is None or v!=v else round(float(v),n))
def tree(t):
    if 'leaf_value' in t: return round(t['leaf_value'],6)
    return [t['split_feature'],float('%.7g'%t['threshold']),tree(t['left_child']),tree(t['right_child'])]
STATE=['elo','a','d','sa','sd','n','form','gd45','p10','streak','over10','membad','membig','e1','e2','e4','e8','offpeak']
def go(name,gmd):
    c=CFG[name]; x,core,F,_=data(name,gmd); lin,allf=pick(name,core,F); y=outcome(x); Y=x.date.dt.year.values; yrs=range(c['y0'],int(Y.max())+1)
    A=lr(x,lin,yrs); B=gb(x,allf,yrs); L=[np.log(np.clip(p,1e-5,1)) for p in(A,B)]
    def sw(Ls,ii,k,prior=200.):
        eq=np.r_[np.full(k,1/k),0,0]; f=lambda w:-np.log(soft(sum(w[j]*Ls[j][ii] for j in range(k))+np.r_[w[k],w[k+1],0])[np.arange(len(ii)),y[ii]]).sum()+prior*((w-eq)**2).sum(); return minimize(f,eq,method='L-BFGS-B',bounds=[(0,None)]*k+[(None,None)]*2).x
    ii=np.where(~np.isnan(A[:,0]))[0]; W=sw(L,ii,2); m,s,cl=fitlr(x[lin].values.astype(float),y); G=lgb.LGBMClassifier(objective='multiclass',n_estimators=220,learning_rate=.03,num_leaves=8,min_child_samples=150,reg_lambda=20,colsample_bytree=.5,subsample=.7,subsample_freq=1,verbose=-1,n_jobs=1,random_state=0).fit(x[allf].astype(float),y)
    raw=load_clubs() if c['club'] else load_intl(); _,T,lv,fe=build(raw,{**c['P'],'from':2026},c['club'],state=True); end=raw.date.max(); day=end+pd.Timedelta(days=7)
    rec=x[Y>=Y.max()-15]; gm=goals.gfit(rec); rho=goals.rhofit(*goals.lam(gm,rec),rec.hg.values,rec.ag.values)
    M=dict(lin=lin,mean=r(m),sd=r(s),coef=r(cl.coef_),int=r(cl.intercept_),allf=allf,trees=[tree(t['tree_structure']) for t in G.booster_.dump_model()['tree_info']],W=r(W),hadv=c['P']['hadv'],goals=r([gm.intercept_,*gm.coef_]),rho=rho,end=str(end.date()))
    M['lg']={k:r([lv['mu'][k],lv['ha'].get(k,.25),lv['smu'].get(k,math.log(4.4)),lv['sha'].get(k,.2)]) for k in lv['mu'] if k in raw[raw.date>end-pd.Timedelta(days=900)].lg.unique()}
    recent=raw[raw.date>end-pd.Timedelta(days=430 if c['club'] else 900)]; cnt=pd.concat([recent.h,recent.a]).value_counts(); act=sorted(k for k in cnt.index if cnt[k]>=(4 if c['club'] else 5)); last={}
    for h,a,l in zip(raw.h,raw.a,raw.lg): last[h]=l; last[a]=l
    ex={}
    if not c['club']:
        ex=perteam(act,day,gmd)
    ce={}
    if c['club']:
        e=pd.read_csv(f'{CACHE}/EloRatings.csv'); e=e[e.date>=(end-pd.Timedelta(days=120)).strftime('%Y-%m-%d')].sort_values('date').groupby('club').elo.last().to_dict()
        # use the club's own latest value in the match table so that names match exactly
        for t,v,dt in zip(np.r_[raw.h,raw.a],np.r_[raw.che,raw.cae],np.r_[raw.date,raw.date]):
            if v==v and pd.Timestamp(dt)>end-pd.Timedelta(days=430): ce[t]=(ce.get(t,(0,0)) if ce.get(t,(0,0))[0]>pd.Timestamp(dt).value else (pd.Timestamp(dt).value,v))
        ce={t:float(e.get(t.split('|')[1],v[1])) for t,v in ce.items()}
    teams=[]
    for t in act:
        f=fe(T[t],day); hs=T[t].eh; q=[]
        for yr in range(2008,end.year+1):
            for mo in(1,7):
                o=pd.Timestamp(yr,mo,1).toordinal(); v=[b for a,b in hs if a<=o]; q.append(round(v[-1]) if v and o<=end.toordinal() else None)
        teams.append([t.split('|')[-1],(last[t] if c['club'] else ''),r([f[k] for k in STATE],4)+[r(ce.get(t),1)],ex.get(t,[]),q])
    ix={t:i for i,t in enumerate(act)}; H={}
    for h,a,hg,ag in zip(*[raw[raw.date>day-pd.Timedelta(days=3650)][k] for k in('h','a','hg','ag')]):
        if h in ix and a in ix: i,j=ix[h],ix[a]; k=(min(i,j),max(i,j)); H.setdefault(k,[]).append(max(-3,min(3,(hg-ag)*(1 if i<j else -1))))
    M['h2h']=[[i,j,int(sum(v[-10:])),min(len(v),10)] for (i,j),v in H.items()]; M['teams']=teams; M['state']=STATE+['cel']; M['ex']=EXN if ex else []
    if c['club']:
        O=x[['OddHome','OddDraw','OddAway']].values.astype(float); ok=(O>1).all(1); iv=1/np.where(ok[:,None],O,np.nan); mk=iv/iv.sum(1,keepdims=True); st=soft(W[0]*L[0]+W[1]*L[1]+np.r_[W[2],W[3],0]); wf_,_=stack([A,B],x,yrs); jj=np.where(ok&~np.isnan(wf_[:,0]))[0]; M['WO']=r(sw([np.log(np.clip(wf_,1e-5,1)),np.log(np.clip(np.nan_to_num(mk,nan=1/3),1e-5,1))],jj,2))
        q=x[x.che.notna()&x.cae.notna()&(Y>=2010)]; ce_=((q.che-q.cae)/400).values; X=np.c_[ce_,np.abs(ce_)]; lc=LogisticRegression(C=10,max_iter=500).fit(X,outcome(q)); g=PoissonRegressor(alpha=0,max_iter=400); s1=g.fit(np.r_[np.c_[ce_,np.ones(len(q))],np.c_[-ce_,np.zeros(len(q))]],np.r_[q.hg,q.ag]); M['x']=dict(coef=r(lc.coef_),int=r(lc.intercept_),g=r([s1.intercept_,*s1.coef_]))
    else: M['pens']=.595
    json.dump(M,open(f'../app/data_{name}.json','w'),ensure_ascii=False,separators=(',',':')); print(name,len(teams),'teams',os.path.getsize(f'../app/data_{name}.json')//1024,'KB',W.round(3),'goals',M['goals'],rho)
    # parity cases: rebuild python probabilities for random fixtures from the exported state
    pickle.dump((m,s,cl,G,W,lin,allf),open(f'{CACHE}/final_{name}.pkl','wb'))
EXN=[]
def perteam(act,day,gmd):
    """team-level player and economy values; the model only uses differences, with missing data counted as zero difference"""
    global EXN
    ref='Brazil'; z=pd.DataFrame(dict(h=act,a=[ref]*len(act),date=day)); p,pn=players(z.copy()); e,n1,n2=economy(z.copy(),gmd); EXN=[k for k in pn if k!='pl_miss']+n1+n2
    base=e.assign(**{k:p[k] for k in pn}); miss=lambda k,i,t:(k.startswith('pl_') and base.pl_miss[i]) or (k.split('_')[-1] in('lpc','lpop','g1','g3') and t!=ref and abs(base[k][i])<1e-12)
    return {t:[(None if miss(k,i,t) else round(float(base[k][i]),5)) for k in EXN] for i,t in enumerate(act)}
if __name__=='__main__': go('intl',sys.argv[1]); go('club',sys.argv[1])
