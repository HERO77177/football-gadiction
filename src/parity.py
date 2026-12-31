# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Random fixtures one week after the data ends: full Python pipeline against the browser engine."""
from wf import *; import pickle,subprocess,random,extras
gmd=sys.argv[1]
for name in('intl','club'):
    c=CFG[name]; M=json.load(open(f'../app/data_{name}.json')); m,s,cl,G,W,lin,allf=pickle.load(open(f'{CACHE}/final_{name}.pkl','rb')); raw=load_clubs() if c['club'] else load_intl(); day=raw.date.max()+pd.Timedelta(days=7); random.seed(3); T=M['teams']; key={}
    for t in set(raw.h[raw.date>day-pd.Timedelta(days=900)])|set(raw.a[raw.date>day-pd.Timedelta(days=900)]): key[t.split('|')[-1] if c['club'] else t]=t
    K=[]
    while len(K)<150:
        i,j=random.sample(range(len(T)),2)
        if c['club'] and (T[i][1][:-1] if T[i][1][-1] in'0123456789C' else T[i][1])!=(T[j][1][:-1] if T[j][1][-1] in '0123456789C' else T[j][1]): continue
        K.append((i,j,0 if c['club'] else random.randint(0,1),'lg' if c['club'] else random.choice(['fr','qual','wc'])))
    q=pd.DataFrame([dict(h=key[T[i][0]],a=key[T[j][0]],neutral=n,kind=k,date=day,hg=0,ag=0,lg=T[i][1] if c['club'] else 'INT') for i,j,n,k in K])
    if c['club']: ce=lambda t:T[t][2][-1]; q['che']=[ce(i) for i,*_ in K]; q['cae']=[ce(j) for _,j,*_ in K]; q[['che','cae']]=q[['che','cae']].astype(float); q['hs']=np.nan; q['as_']=np.nan
    x=build(pd.concat([raw,q],ignore_index=True),{**c['P'],'from':2026},c['club']); x=x[x.date==day].reset_index(drop=True); x,core,F=prep(x,c['club'])
    if not c['club']: x,_=players(x); x,_,_=economy(x,gmd)
    x['d_m30']=0.; x['d_rest']=0.; p1=cl.predict_proba((x[lin].values.astype(float)-m)/s); p2=G.predict_proba(x[allf].astype(float)); p=soft(W[0]*np.log(p1)+W[1]*np.log(p2)+np.r_[W[2],W[3],0])
    js="const Q=require('../app/engine.js'),M=Q.init(require('../app/data_%s.json'));console.log(JSON.stringify(%s.map(([i,j,n,k])=>{const r=Q.raw(M,i,j,{neutral:n,kind:k==='wc'?'big':k});return[r.p,r.p1,r.p2]})))"%(name,json.dumps(K)); o=json.loads(subprocess.run(['node','-e',js],capture_output=True,text=True,check=True).stdout); o=np.array(o)
    print(name,'largest gap: final',np.abs(o[:,0]-p).max().round(5),'rating part',np.abs(o[:,1]-p1).max().round(5),'trees',np.abs(o[:,2]-p2).max().round(5),'mean final gap',np.abs(o[:,0]-p).mean().round(6))
