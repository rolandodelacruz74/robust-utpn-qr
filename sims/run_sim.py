# Estudios S1 (modelo) y S2 (contaminacion). Uso:
#   python3 run_sim.py S1 <lambda0> <n> <R>
#   python3 run_sim.py S2 <escenario> <R>        (n = 500, lambda0 = 0.75)
#   python3 run_sim.py S2m <escenario> <R>       (n = 500, lambda0 = -1)
# Guarda results/<etiqueta>.npz con estimaciones, errores estandar sandwich, errores de cuantiles y c_hat por replica.
import sys, os, time
import numpy as np
import core as C
import tml1 as A

ESTS = ["MLE", "MDPDE 0.1", "MDPDE 0.25", "MDPDE 0.5", "MDPDE-T 0.01", "MDPDE-T c_hat", "2TML-FS"]
S2_SCEN = {
    "0": ("sin contaminacion", []),
    "1": ("2% en z=0.001", [(0.02, "pt", 0.001)]),
    "2": ("5% en z=0.001", [(0.05, "pt", 0.001)]),
    "3": ("10% en z=0.001", [(0.10, "pt", 0.001)]),
    "4": ("5% U(0,0.02)", [(0.05, "unif", 0.02)]),
    "5": ("2% en z=3", [(0.02, "pt", 3.0)]),
    "6": ("5% en z=3", [(0.05, "pt", 3.0)]),
    "7": ("10% en z=3", [(0.10, "pt", 3.0)]),
    "8": ("5% z=0.001 + 5% z=3", [(0.05, "pt", 0.001), (0.05, "pt", 3.0)]),
}

def one_rep(X, z):
    k = X.shape[1] + 1; th = np.full((len(ESTS), k), np.nan); se = np.full((len(ESTS), k), np.nan); ch = np.nan
    rob = A.start(X, np.log(z)); st = C.starts(X, z, rob)
    for i, (al, c) in enumerate([(0.0, 0.0), (0.1, 0.0), (0.25, 0.0), (0.5, 0.0), (0.25, 0.01)]):
        t = C.fit(X, z, al, c, st); th[i] = t
        if t[-1] > C.FACE_LAM:
            try:
                se[i] = C.sandwich_se(X, z, al, c, t)[0]
            except np.linalg.LinAlgError:
                pass
    try:
        ch, t, s = C.select_c(X, z, 0.25, st); th[5] = t
        if t[-1] > C.FACE_LAM: se[5] = s
    except np.linalg.LinAlgError:
        pass
    try:
        b, l, o = A.tml1_fs(X, z, steps=2, start_val=rob)
        th[6] = np.append(b, l)
        se[6] = A.sandwich_fs(X, z, b, l, o["wts"], o["h"], o["phistar"])
    except (np.linalg.LinAlgError, ValueError, RuntimeError, FloatingPointError):
        pass                                   # fallo numerico del 2TML-FS: se cuenta como fallo (theta = NaN)
    if not np.all(np.isfinite(th[6])):
        th[6] = np.nan; se[6] = np.nan
    return th, se, ch

def run(label, lam0, n, R, cont, seed):
    rng = np.random.default_rng(seed)
    th0 = np.append(C.BETA0, lam0); q0 = C.q_y(th0, C.XREF)
    TH = np.full((R, len(ESTS), 4), np.nan); SE = np.full_like(TH, np.nan)
    QMSE = np.full((R, len(ESTS), len(C.TAUS)), np.nan); QME = np.full_like(QMSE, np.nan); CH = np.full(R, np.nan)
    t0 = time.time()
    for r in range(R):
        X = C.design(n, rng); z = C.sample_z(X, C.BETA0, lam0, rng)
        if cont:
            z = C.contaminate(z, X, cont, C.BETA0, rng)
        th, se, ch = one_rep(X, z)
        TH[r], SE[r], CH[r] = th, se, ch
        for i in range(len(ESTS)):
            if np.all(np.isfinite(th[i])):
                d = C.q_y(th[i], C.XREF) - q0
                QMSE[r, i] = (d ** 2).mean(axis=1); QME[r, i] = d.mean(axis=1)
        if (r + 1) % 100 == 0:
            print(f"{label}: {r+1}/{R} ({time.time()-t0:.0f} s)", flush=True)
    os.makedirs("results", exist_ok=True)
    np.savez(f"results/{label}.npz", TH=TH, SE=SE, QMSE=QMSE, QME=QME, CH=CH, th0=th0, n=n, R=R, ests=np.array(ESTS),
             cont=np.array(repr(cont)), seed=seed)
    print(f"{label}: listo en {time.time()-t0:.0f} s", flush=True)

if __name__ == "__main__":
    st = sys.argv[1]
    if st == "S1":
        lam0, n, R = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        seed = 10000 + int(round(100 * (lam0 + 2))) * 10 + {100: 1, 250: 2, 500: 3, 1000: 4}[n]
        run(f"S1_lam{lam0:g}_n{n}", lam0, n, R, [], seed)
    elif st == "S2":
        sc, R = sys.argv[2], int(sys.argv[3])
        run(f"S2_sc{sc}", 0.75, 500, R, S2_SCEN[sc][1], 20000 + int(sc))
    elif st == "S2m":                       # mismos escenarios con lambda0 = -1 (cerca de la cara)
        sc, R = sys.argv[2], int(sys.argv[3])
        run(f"S2m_sc{sc}", -1.0, 500, R, S2_SCEN[sc][1], 21000 + int(sc))
