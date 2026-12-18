import os, sys, time, multiprocessing as mp, numpy as np
sys.dont_write_bytecode=True
import os; SIMS=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,SIMS)
import core as C, run_sim as RS
from scipy.optimize import minimize
CFG=[(0.0,0.0),(0.1,0.0),(0.25,0.0),(0.5,0.0),(0.25,0.01)]
def lb(X,z,al,c,th0):
    bnds=[(None,None)]*(len(th0)-1)+[C.LAM_BOUNDS]
    r=minimize(C.obj,th0,args=(X,z,al,c),jac=True,method="L-BFGS-B",bounds=bnds,options={"maxiter":5000,"ftol":1e-15,"gtol":1e-10})
    return r.x,r.fun,bool(r.success)
def cell(lab):
    if lab.startswith('S1'):
        lam0,n=-1.0,int(lab.split('_n')[1]); seed=10000+int(round(100*(lam0+2)))*10+{100:1,250:2}[n]; cont=[]
    else:
        s,sc=lab.split('_sc'); lam0=0.75 if s=='S2' else -1.0; n=500; cont=RS.S2_SCEN[sc][1]; seed=(20000 if s=='S2' else 21000)+int(sc)
    d=np.load(f'results/conv_{lab}.npz'); TH,OK=d['TH'],d['OK']
    rng=np.random.default_rng(seed); R=TH.shape[0]
    TH2=TH.copy(); F1=np.full((R,5),np.nan); F2=np.full((R,5),np.nan); OK2=OK.copy()
    for r in range(R):
        X=C.design(n,rng); z=C.sample_z(X,C.BETA0,lam0,rng)
        if cont: z=C.contaminate(z,X,cont,C.BETA0,rng)
        for i,(al,c) in enumerate(CFG):
            if OK[r,i]: continue
            th=TH[r,i]; F1[r,i]=C.obj(th,X,z,al,c)[0]; ok=False
            for _ in range(3):
                th2,f2,ok=lb(X,z,al,c,th)
                if f2<=C.obj(th,X,z,al,c)[0]: th=th2
                if ok: break
            TH2[r,i]=th; F2[r,i]=C.obj(th,X,z,al,c)[0]; OK2[r,i]=ok
    np.savez(f'results/polish_{lab}.npz',TH2=TH2,F1=F1,F2=F2,OK2=OK2)
    return lab
if __name__=='__main__':
    labs=sorted(f[5:-4] for f in os.listdir('results') if f.startswith('conv_'))
    t0=time.time()
    with mp.get_context('fork').Pool(7) as P:
        for lab in P.imap_unordered(cell,labs): print('done',lab,round(time.time()-t0),flush=True)
    print('ALL DONE',flush=True)
