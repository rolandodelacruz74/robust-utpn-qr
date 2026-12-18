# Estimador adicional (agregado tras el escenario lambda0 = -1): MDPDE-T con alpha = 0.5 y c_hat de la prueba de banda
# (tambien con alpha = 0.5). Reproduce exactamente las muestras de run_sim.py (mismas semillas y mismo flujo aleatorio).
# Uso: python3 run_extra.py <etiqueta de resultados, p.ej. S2m_sc8>
import sys, time
import numpy as np
import core as C
import tml1 as A
from run_sim import S2_SCEN

def spec(label):
    if label.startswith("S1_"):
        lam = float(label.split("lam")[1].split("_")[0]); n = int(label.split("_n")[1])
        seed = 10000 + int(round(100 * (lam + 2))) * 10 + {100: 1, 250: 2, 500: 3, 1000: 4}[n]
        return lam, n, [], seed
    sc = label.split("sc")[1]
    if label.startswith("S2m_"):
        return -1.0, 500, S2_SCEN[sc][1], 21000 + int(sc)
    return 0.75, 500, S2_SCEN[sc][1], 20000 + int(sc)

if __name__ == "__main__":
    label = sys.argv[1]; lam0, n, cont, seed = spec(label)
    base = np.load(f"results/{label}.npz"); assert int(base["seed"]) == seed
    R = int(base["R"]); rng = np.random.default_rng(seed)
    th0 = np.append(C.BETA0, lam0); q0 = C.q_y(th0, C.XREF)
    TH = np.full((R, 1, 4), np.nan); SE = np.full_like(TH, np.nan); QMSE = np.full((R, 1, 3), np.nan); CH = np.full(R, np.nan)
    t0 = time.time()
    for r in range(R):
        X = C.design(n, rng); z = C.sample_z(X, C.BETA0, lam0, rng)
        if cont:
            z = C.contaminate(z, X, cont, C.BETA0, rng)
        st = C.starts(X, z, A.start(X, np.log(z)))
        if r < 2:   # control de reproduccion: MDPDE_0.25 debe coincidir con el guardado
            chk = C.fit(X, z, 0.25, 0.0, st); assert np.allclose(chk, base["TH"][r, 2], atol=1e-6), (chk, base["TH"][r, 2])
        try:
            ch, t, s = C.select_c(X, z, 0.5, st)
            TH[r, 0] = t; CH[r] = ch
            if t[-1] > C.FACE_LAM: SE[r, 0] = s
            QMSE[r, 0] = ((C.q_y(t, C.XREF) - q0) ** 2).mean(axis=1)
        except np.linalg.LinAlgError:
            pass
        if (r + 1) % 250 == 0: print(f"{label}: {r+1}/{R} ({time.time()-t0:.0f} s)", flush=True)
    np.savez(f"results/X_{label}.npz", TH=TH, SE=SE, QMSE=QMSE, QME=QMSE * np.nan, CH=CH, th0=th0, n=n, R=R,
             ests=np.array(["MDPDE-T 0.5 c_hat"]), cont=np.array(repr(cont)), seed=seed)
    print(f"{label}: listo en {time.time()-t0:.0f} s", flush=True)
