import os, sys, time, multiprocessing as mp, numpy as np
sys.dont_write_bytecode=True
import os; SIMS=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,SIMS)
import core as C, run_sim as RS
from scipy.optimize import minimize
CFG=[(0.0,0.0),(0.1,0.0),(0.25,0.0),(0.5,0.0),(0.25,0.01)]
LO,HI=C.LAM_BOUNDS
def pgrad(th,g):
    g=g.copy()
    if th[-1]<=LO+1e-9 and g[-1]>0: g[-1]=0
    if th[-1]>=HI-1e-9 and g[-1]<0: g[-1]=0
    return np.max(np.abs(g))
def cell(lab):
    if lab.startswith('S1'):
        lam0,n=-1.0,int(lab.split('_n')[1]); seed=10000+int(round(100*(lam0+2)))*10+{100:1,250:2}[n]; cont=[]
    else:
        s,sc=lab.split('_sc'); lam0=0.75 if s=='S2' else -1.0; n=500; cont=RS.S2_SCEN[sc][1]; seed=(20000 if s=='S2' else 21000)+int(sc)
    d=np.load(f'results/conv_{lab}.npz'); TH,OK=d['TH'],d['OK']
    rng=np.random.default_rng(seed); R=TH.shape[0]
    PG=np.full((R,5),np.nan); NM=np.full((R,5,4),np.nan); DF=np.full((R,5),np.nan)
    for r in range(R):
        X=C.design(n,rng); z=C.sample_z(X,C.BETA0,lam0,rng)
        if cont: z=C.contaminate(z,X,cont,C.BETA0,rng)
        for i,(al,c) in enumerate(CFG):
            if OK[r,i]: continue
            th=TH[r,i]; f,g=C.obj(th,X,z,al,c); PG[r,i]=pgrad(th,g)
            if th[-1]>=-15:   # off-face: independent optimizer from the stopping point
                fun=lambda t: C.obj(t,X,z,al,c)[0] if LO<=t[-1]<=HI else 1e10
                res=minimize(fun,th,method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-15,'maxiter':20000,'maxfev':40000,'initial_simplex':np.vstack([th]+[th+0.05*np.eye(4)[k] for k in range(4)])})
                NM[r,i]=res.x; DF[r,i]=f-res.fun
    np.savez(f'results/grad_{lab}.npz',PG=PG,NM=NM,DF=DF)
    return lab
if __name__=='__main__':
    labs=sorted(f[5:-4] for f in os.listdir('results') if f.startswith('conv_'))
    with mp.get_context('fork').Pool(7) as P:
        for lab in P.imap_unordered(cell,labs): print('done',lab,flush=True)
    print('ALL DONE',flush=True)
