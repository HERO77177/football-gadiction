// Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
// Football Gadiction forecasting engine. Same arithmetic as src/*.py; checked by src/parity.py.
const QA=(()=>{
const cl=(v,a,b)=>Math.max(a,Math.min(b,v)),soft=z=>{const m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),s=e[0]+e[1]+e[2];return e.map(v=>v/s)};
const walk=(t,x)=>{while(Array.isArray(t))t=x[t[0]]<=t[1]?t[2]:t[3];return t};
function init(M){M.S=Object.fromEntries(M.state.map((k,i)=>[k,i]));M.H=new Map(M.h2h.map(r=>[r[0]+'_'+r[1],r]));M.lgk=Object.keys(M.lg);return M}
function feats(M,i,j,o){const club=!!M.WO,A=M.teams[i],B=M.teams[j],a=k=>A[2][M.S[k]],b=k=>B[2][M.S[k]],L=M.lg[club?A[1]:'INT']||M.lg[M.lgk[0]],h=o.neutral?0:1,f={};
 const eh=1/(1+10**((b('elo')-a('elo')-M.hadv*h)/400)),lh=Math.exp(cl(L[0]+L[1]*h/2+a('a')-b('d'),-3,1.9)),la=Math.exp(cl(L[0]-L[1]*h/2+b('a')-a('d'),-3,1.9));
 f.le=Math.log(eh/(1-eh));f.gd=Math.log(lh)-Math.log(la);f.gs=Math.log(lh)+Math.log(la);f.ale=Math.abs(f.le);f.agd=Math.abs(f.gd);f.home=h;f.fr=o.kind==='fr'?1:0;f.big=o.kind==='big'?1:0;
 for(const k of M.state)if(k!=='cel')f['d_'+k]=a(k)-b(k);f.d_m30=0;f.d_rest=0;f.exper=Math.log1p(Math.min(a('n'),b('n')));f.lexp=f.le*f.exper;
 const r=M.H.get(Math.min(i,j)+'_'+Math.max(i,j));f.h2h=r?(i<j?1:-1)*r[2]/(r[3]+3):0;f.h2hn=r?r[3]:0;
 if(club){const sh=Math.exp(cl(L[2]+L[3]/2+a('sa')-b('sd'),-1,3)),sa=Math.exp(cl(L[2]-L[3]/2+b('sa')-a('sd'),-1,3));f.sgd=Math.log(sh)-Math.log(sa);f.sgs=Math.log(sh)+Math.log(sa);const x=a('cel'),y=b('cel'),m=x==null||y==null;f.cel=m?f.le/Math.log(10):(x-y)/400;f.celm=m?1:0}
 else{let miss=0;M.ex.forEach((k,q)=>{const x=A[3][q],y=B[3][q];if(x==null||y==null){f[k]=0;if(k.startsWith('pl_'))miss=1}else f[k]=k.startsWith('ec')?cl(x-y,-8,8):x-y});f.pl_miss=miss}
 return{f,lh,la}}
function raw(M,i,j,o){const{f,lh,la}=feats(M,i,j,o),z=M.lin.map((k,q)=>(f[k]-M.mean[q])/M.sd[q]),p1=soft(M.coef.map((c,r)=>c.reduce((s,v,q)=>s+v*z[q],M.int[r]))),x=M.allf.map(k=>f[k]),t=[0,0,0];M.trees.forEach((r,n)=>t[n%3]+=walk(r,x));
 const p2=soft(t),W=M.W,lg=v=>Math.log(cl(v,1e-5,1)),p=soft([0,1,2].map(k=>W[0]*lg(p1[k])+W[1]*lg(p2[k])+(k<2?W[2+k]:0))),G=M.goals,gl=(a,b)=>cl(Math.exp(G[0]+G[1]*Math.log(a)+G[2]*Math.log(b)),.1,8);
 return{p,p1,p2,f,z,l1:gl(lh,la),l2:gl(la,lh)}}
function cross(M,i,j,o){const a=M.teams[i][2][M.S.cel],b=M.teams[j][2][M.S.cel];if(a==null||b==null)return null;const d=(a-b)/400-(o.neutral?.15:0),X=M.x,p=soft(X.coef.map((c,r)=>c[0]*d+c[1]*Math.abs(d)+X.int[r])),g=X.g;return{p,l1:Math.exp(g[0]+g[1]*d+g[2]*(o.neutral?.5:1)),l2:Math.exp(g[0]-g[1]*d+g[2]*(o.neutral?.5:0)),cross:1}}
function matrix(l1,l2,rho,p,n=11){const f=l=>{const r=[Math.exp(-l)];for(let k=1;k<n;k++)r.push(r[k-1]*l/k);return r},a=f(l1),b=f(l2),m=a.map(x=>b.map(y=>x*y));m[0][0]*=1-rho*l1*l2;m[0][1]*=1+rho*l1;m[1][0]*=1+rho*l2;m[1][1]*=1-rho;const s=[0,0,0],c=(i,j)=>i>j?0:i===j?1:2;m.forEach((r,i)=>r.forEach((v,j)=>s[c(i,j)]+=v));return m.map((r,i)=>r.map((v,j)=>v/s[c(i,j)]*p[c(i,j)]))}
const mix=(a,b)=>a.map((v,k)=>(v+b[2-k])/2);
function predict(M,i,j,o={}){const club=!!M.WO,ct=t=>M.teams[t][1].replace(/\d|C$/g,'');let r;
 if(club&&ct(i)!==ct(j)){r=cross(M,i,j,o);if(!r)return null}
 else{r=raw(M,i,j,o);if(o.neutral){const q=raw(M,j,i,o);r={...r,p:mix(r.p,q.p),l1:(r.l1+q.l2)/2,l2:(r.l2+q.l1)/2}}}
 r.model=r.p;if(club&&o.odds&&o.odds.every(v=>v>1)){const v=o.odds.map(q=>1/q),s=v[0]+v[1]+v[2];r.market=v.map(q=>q/s);r.margin=s-1;const W=M.WO;r.p=soft([0,1,2].map(k=>W[0]*Math.log(r.model[k])+W[1]*Math.log(r.market[k])+(k<2?W[2+k]:0)))}
 const m=r.m=matrix(r.l1,r.l2,M.rho,r.p);let over=0,btts=0,e1=0,e2=0;const L=[];m.forEach((q,a)=>q.forEach((v,b)=>{if(a+b>2)over+=v;if(a&&b)btts+=v;e1+=a*v;e2+=b*v;L.push([a,b,v])}));L.sort((x,y)=>y[2]-x[2]);Object.assign(r,{over,btts,e1,e2,scores:L.slice(0,5)});
 if(M.pens){const d=(M.teams[i][2][M.S.elo]-M.teams[j][2][M.S.elo])/400,q=1/(1+Math.exp(-M.pens*d));r.pen=q;r.adv=r.p[0]+r.p[1]*q}
 return r}
return{init,predict,raw,feats}})();
if(typeof module!=='undefined')module.exports=QA;
