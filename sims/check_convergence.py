# Chequeo de convergencia del optimizador (evaluacion del EJS, 2026-12-17).
# Reajusta, con las mismas semillas de run_sim.py, MLE y MDPDE (alpha 0.1, 0.25, 0.5) y MDPDE-T (0.25, c=0.01),
# registrando si la busqueda L-BFGS-B seleccionada (minimo de los tres inicios) termino con exito.
# Uso: python3 check_convergence.py S2 <escenario> <R>  |  S2m <escenario> <R>  |  S1 <lambda0> <n> <R>
import sys, time, numpy as np
sys.dont_write_bytecode = True
import core as C, tml1 as A, run_sim as RS
from scipy.optimize import minimize
CFG = [(0.0, 0.0), (0.1, 0.0), (0.25, 0.0), (0.5, 0.0), (0.25, 0.01)]

def local_fit_flag(X, z, alpha, c, th0):
    bnds = [(None, None)] * (len(th0) - 1) + [C.LAM_BOUNDS]
    th0 = th0.copy(); th0[-1] = np.clip(th0[-1], *C.LAM_BOUNDS)
    r = minimize(C.obj, th0, args=(X, z, alpha, c), jac=True, method="L-BFGS-B", bounds=bnds,
                 options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10})
    f = r.fun if np.isfinite(r.fun) and r.fun < 1e9 else np.inf
    return r.x, f, bool(r.success)

def run(label, lam0, n, R, cont, seed):
    rng = np.random.default_rng(seed)
    TH = np.full((R, 5, 4), np.nan); OK = np.zeros((R, 5), bool); t0 = time.time()
    for r in range(R):
        X = C.design(n, rng); z = C.sample_z(X, C.BETA0, lam0, rng)
        if cont: z = C.contaminate(z, X, cont, C.BETA0, rng)
        st = C.starts(X, z, A.start(X, np.log(z)))
        for i, (al, c) in enumerate(CFG):
            best = None
            for th0 in st:
                th, f, ok = local_fit_flag(X, z, al, c, th0)
                if best is None or f < best[1]: best = (th, f, ok)
            TH[r, i], OK[r, i] = best[0], best[2]
    np.savez(f"results/conv_{label}.npz", TH=TH, OK=OK, seed=seed)
    print(label, f"{time.time()-t0:.0f} s", flush=True)

if __name__ == "__main__":
    s = sys.argv[1]
    if s == "S1":
        lam0, n, R = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        seed = 10000 + int(round(100 * (lam0 + 2))) * 10 + {100: 1, 250: 2, 500: 3, 1000: 4}[n]
        run(f"S1_lam{lam0:g}_n{n}", lam0, n, R, [], seed)
    elif s in ("S2", "S2m"):
        sc, R = sys.argv[2], int(sys.argv[3])
        run(f"{s}_sc{sc}", 0.75 if s == "S2" else -1.0, 500, R, RS.S2_SCEN[sc][1], (20000 if s == "S2" else 21000) + int(sc))
