import os, sys, time, multiprocessing as mp
sys.dont_write_bytecode=True
import os; SIMS=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,SIMS)
import importlib.util
spec=importlib.util.spec_from_file_location('cc',SIMS+'/check_convergence.py'); cc=importlib.util.module_from_spec(spec); spec.loader.exec_module(cc)
import run_sim as RS
JOBS=[('S2',sc) for sc in '5678']+[('S2m',sc) for sc in '12345678']+[('S1','-1','100'),('S1','-1','250')]
def work(j):
    t0=time.time()
    if j[0]=='S1':
        lam0,n=float(j[1]),int(j[2]); seed=10000+int(round(100*(lam0+2)))*10+{100:1,250:2}[n]
        cc.run(f"S1_lam{lam0:g}_n{n}",lam0,n,1000,[],seed)
    else:
        s,sc=j; cc.run(f"{s}_sc{sc}",0.75 if s=='S2' else -1.0,500,1000,RS.S2_SCEN[sc][1],(20000 if s=='S2' else 21000)+int(sc))
    return j,time.time()-t0
if __name__=='__main__':
    os.makedirs('results',exist_ok=True)
    with mp.get_context('fork').Pool(7) as P:
        for j,dt in P.imap_unordered(work,JOBS):
            print('done',j,round(dt),'s',flush=True)
    print('ALL DONE',flush=True)
