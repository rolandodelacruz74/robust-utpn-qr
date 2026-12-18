# Chequeo de convergencia, parte 2: MDPDE-T con c_hat (alpha 0.25 y 0.5) en las 14 celdas cercanas a la cara, y S3.
import os, sys, time, multiprocessing as mp, numpy as np
sys.dont_write_bytecode=True
import os; SIMS=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,SIMS)
import core as C, tml1 as A, run_sim as RS
from scipy.optimize import minimize
LO,HI=C.LAM_BOUNDS
REC={}
def lb(X,z,al,c,th0):
    bnds=[(None,None)]*(len(th0)-1)+[C.LAM_BOUNDS]
    return minimize(C.obj,th0,args=(X,z,al,c),jac=True,method="L-BFGS-B",bounds=bnds,options={"maxiter":5000,"ftol":1e-15,"gtol":1e-10})
def local_fit_flag(X,z,al,c,th0,polish=False):
    th0=th0.copy(); th0[-1]=np.clip(th0[-1],*C.LAM_BOUNDS)
    r=lb(X,z,al,c,th0); ok=bool(r.success)
    if polish and not r.success:
        r2=lb(X,z,al,c,r.x)
        if np.isfinite(r2.fun) and r2.fun<=r.fun: r=r2; ok=bool(r2.success)
    f=r.fun if np.isfinite(r.fun) and r.fun<1e9 else np.inf
    return r.x,f,ok
def fit_flag(X,z,al,c,st,polish=False):
    best=None
    for th0 in st:
        th,f,ok=local_fit_flag(X,z,al,c,th0,polish)
        if best is None or f<best[1]: best=(th,f,ok)
    REC[(al,c)]=best[2]
    return best[0]
C.fit=fit_flag   # select_c llama a fit del modulo
def pgrad(th,g):
    g=g.copy()
    if th[-1]<=LO+1e-9 and g[-1]>0: g[-1]=0
    if th[-1]>=HI-1e-9 and g[-1]<0: g[-1]=0
    return float(np.max(np.abs(g)))
def check(X,z,al,c,th):
    f,g=C.obj(th,X,z,al,c); pg=pgrad(th,g); df=np.nan; dth=np.nan; nfc=0
    if th[-1]>=-15:
        fun=lambda t: C.obj(t,X,z,al,c)[0] if LO<=t[-1]<=HI else 1e10
        res=minimize(fun,th,method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-15,'maxiter':20000,'maxfev':40000,'initial_simplex':np.vstack([th]+[th+0.05*np.eye(len(th))[k] for k in range(len(th))])})
        df=f-res.fun; dth=float(np.max(np.abs(res.x-th))); nfc=int(res.x[-1]<-15)
    return pg,df,dth,nfc
def spec(lab):
    if lab.startswith('S1'):
        lam0,n=-1.0,int(lab.split('_n')[1]); return lam0,n,[],10000+int(round(100*(lam0+2)))*10+{100:1,250:2}[n]
    s,sc=lab.split('_sc'); return (0.75 if s=='S2' else -1.0),500,RS.S2_SCEN[sc][1],(20000 if s=='S2' else 21000)+int(sc)
def job_chat(args):
    lab,al=args; lam0,n,cont,seed=spec(lab); rng=np.random.default_rng(seed)
    ref_f=f'{SIMS}/results/{lab}.npz' if al==0.25 else f'{SIMS}/results/X_{lab}.npz'
    if not os.path.exists(ref_f): return (lab,al,None)
    ref=np.load(ref_f)['TH'][:,5 if al==0.25 else 0]
    R=ref.shape[0]; out=[]
    for r in range(R):
        X=C.design(n,rng); z=C.sample_z(X,C.BETA0,lam0,rng)
        if cont: z=C.contaminate(z,X,cont,C.BETA0,rng)
        st=C.starts(X,z,A.start(X,np.log(z))); REC.clear()
        try: ch,th,_=C.select_c(X,z,al,st)
        except np.linalg.LinAlgError: out.append((r,np.nan,1,np.nan,np.nan,np.nan,0,np.nan)); continue
        ok=REC[(al,ch)]; d=float(np.nanmax(np.abs(th-ref[r]))) if np.all(np.isfinite(ref[r])) else np.nan
        pg=df=dth=np.nan; nfc=0
        if not ok: pg,df,dth,nfc=check(X,z,al,ch,th)
        out.append((r,ch,int(ok),pg,df,dth,nfc,d,float(th[-1]),float(ref[r][-1])))
    np.save(f'results/chat_{lab}_a{al}.npy',np.array(out,dtype=object),allow_pickle=True)
    return (lab,al,len(out))
T_STAR={0.1:10.3,0.25:7.5,0.5:6.25,1.0:5.8}; EPS_U={0.1:0.0215,0.25:0.0647,0.5:0.136,1.0:0.222}; FRAC=[0.5,0.75,1.0,1.25,1.5,2.0]
def job_s3(args):
    al,n,fi=args; f=FRAC[fi]; eps=f*EPS_U[al]; R=200 if n==500 else 100
    rng=np.random.default_rng(30000+int(al*100)*100+fi*10+(1 if n==500 else 2))
    ref=np.load(f'{SIMS}/results/S3_a{al:g}_n{n}.npz')[f'f{f}']
    out=[]
    for r in range(R):
        X=C.design(n,rng); z=C.sample_z(X,C.BETA0,0.75,rng)
        z=C.contaminate(z,X,[(eps,"eqv",T_STAR[al],"ceil")],C.BETA0,rng)
        st=C.starts(X,z,A.start(X,np.log(z)))
        for k,a in enumerate((al,0.0)):
            REC.clear(); th=fit_flag(X,z,a,0.0,st,polish=True); ok=REC[(a,0.0)]
            pg=df=dth=np.nan; nfc=0
            if not ok: pg,df,dth,nfc=check(X,z,a,0.0,th)
            out.append((r,k,int(ok),pg,df,dth,nfc,float(th[-1]),float(ref[r,k])))
    np.save(f'results/s3_a{al}_n{n}_f{f}.npy',np.array(out,dtype=float))
    return (al,n,f,len(out))
if __name__=='__main__':
    os.makedirs('results',exist_ok=True)
    labs=sorted(f[5:-4] for f in os.listdir('results') if f.startswith('conv_') and f.endswith('.npz'))
    jobs=[('c',(l,a)) for l in labs for a in (0.25,0.5)]+[('s',(al,n,fi)) for al in (0.1,0.25,0.5,1.0) for n in (500,2000) for fi in range(6)]
    def run(j): return job_chat(j[1]) if j[0]=='c' else job_s3(j[1])
    t0=time.time()
    with mp.get_context('fork').Pool(7) as P:
        for res in P.imap_unordered(run,jobs): print('done',res,round(time.time()-t0),flush=True)
    print('ALL DONE',flush=True)
