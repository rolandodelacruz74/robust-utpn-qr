# Estudio S3: ruptura hacia la cara bajo masa puntual equivariante en escala, z = t* sigma0(x), en la peor ubicacion t*
# (theory/breakdown_reg.tex, Tabla de cotas; lambda0 = 0.75). Para cada alpha, eps = f * eps_U con eps_U la cota superior
# certificada. Se registra la fraccion de ajustes en la cara (lambda_hat < -15) del MDPDE(alpha), del MLE y del 2TML-FS.
# Uso: python3 run_breakdown.py <alpha> <n> <R>
import sys, time, os
import numpy as np
import core as C
import tml1 as A

T_STAR = {0.1: 10.3, 0.25: 7.5, 0.5: 6.25, 1.0: 5.8}   # pares (eps_U, t) certificados (breakdown_reg.tex, Prop. de certificacion)
EPS_L = {0.1: 0.019, 0.25: 0.053, 0.5: 0.074, 1.0: 0.058}
EPS_U = {0.1: 0.0215, 0.25: 0.0647, 0.5: 0.136, 1.0: 0.222}
FRAC = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

if __name__ == "__main__":
    al, n, R = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    lam0 = 0.75; out = {}
    t0 = time.time()
    for fi, f in enumerate(FRAC):
        eps = f * EPS_U[al]
        rng = np.random.default_rng(30000 + int(al * 100) * 100 + fi * 10 + (1 if n == 500 else 2))
        LAM = np.full((R, 3), np.nan)
        for r in range(R):
            X = C.design(n, rng); z = C.sample_z(X, C.BETA0, lam0, rng)
            z = C.contaminate(z, X, [(eps, "eqv", T_STAR[al], "ceil")], C.BETA0, rng)   # fraccion realizada >= f eps_U
            rob = A.start(X, np.log(z)); st = C.starts(X, z, rob)
            LAM[r, 0] = C.fit(X, z, al, 0.0, st, polish=True)[-1]
            LAM[r, 1] = C.fit(X, z, 0.0, 0.0, st, polish=True)[-1]
            try:
                LAM[r, 2] = A.tml1_fs(X, z, steps=2, start_val=rob)[1]
            except (np.linalg.LinAlgError, ValueError, RuntimeError, FloatingPointError):
                pass
        face = (LAM < C.FACE_LAM).mean(axis=0)
        out[f] = LAM
        print(f"alpha={al} n={n} eps={eps:.4f} realizado={int(np.ceil(eps*n-1e-9))/n:.4f} (f={f}): cara MDPDE {face[0]:.3f}  MLE {face[1]:.3f}  2TML-FS {face[2]:.3f}"
              f"  [2TML NaN {np.isnan(LAM[:,2]).sum()}]  ({time.time()-t0:.0f} s)", flush=True)
    os.makedirs("results", exist_ok=True)
    np.savez(f"results/S3_a{al:g}_n{n}.npz", **{f"f{f}": v for f, v in out.items()}, eps_real=np.array([int(np.ceil(f*EPS_U[al]*n-1e-9))/n for f in FRAC]), eps_U=EPS_U[al], eps_L=EPS_L[al], t=T_STAR[al])
