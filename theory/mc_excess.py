# Monte Carlo del diagnostico de exceso en el borde y de la seleccion de c.
# Diseno del Estudio C, lambda0 = 0.75, n = 500, alpha = 0.25. Grilla c in {0.0025, 0.005, 0.01, 0.02, 0.04}.
# Reporta: tamano/potencia de la prueba de banda (0, c] con c = 0.01 (nivel 5%, unilateral), distribucion de c_hat
# (Bonferroni 5% sobre 5 bandas), y sesgo/RMSE/cobertura de lambda para MDPDE-T con c = 0.01 fijo y con c = c_hat.
import sys
import numpy as np
from scipy.stats import norm
import mc_trunc as m
import excess as ex
from mc_tml import sandwich

N_OBS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
R = int(sys.argv[2]) if len(sys.argv) > 2 else 500
WHICH = sys.argv[3] if len(sys.argv) > 3 else "0123456"
GRID = [0.0025, 0.005, 0.01, 0.02, 0.04]
A = 0.25
SCEN = [("sin contaminacion", []),
        ("1% en z=0.001", [(0.01, "pt", 0.001)]),
        ("2% en z=0.001", [(0.02, "pt", 0.001)]),
        ("5% en z=0.001", [(0.05, "pt", 0.001)]),
        ("5% U(0,0.02) en z", [(0.05, "unif", 0.02)]),
        ("5% en z=3 (solo cola)", [(0.05, "pt", 3.0)]),
        ("5% z=0.001 + 5% z=3", [(0.05, "pt", 0.001), (0.05, "pt", 3.0)])]

if __name__ == "__main__":
    print(f"n = {N_OBS}, R = {R}, alpha = {A}, grilla c = {GRID}; prueba unilateral al 5% con correccion de continuidad y asimetria; seleccion con Bonferroni 5%/5 y la misma correccion.")
    for si in [int(ch) for ch in WHICH]:
        lab, cont = SCEN[si]
        rng = np.random.default_rng(7000 + si)
        rej, chat, est_fix, est_sel, cov_fix, cov_sel, tvals = [], [], [], [], [], [], []
        for r in range(R):
            X = m.design(N_OBS, rng); z = m.sample_z(X, rng)
            free = np.ones(N_OBS, bool)
            for eps, kind, val in cont:
                msk = free & (rng.random(N_OBS) < eps / free.mean())
                z[msk] = val if kind == "pt" else rng.random(msk.sum()) * val
                free &= ~msk
            st = ex.start_value(X, z)
            c_hat, Ts, fits = ex.select_c(X, z, GRID, A, start=st)
            t01 = Ts[:3]  # bandas hasta c = 0.01
            # prueba de una banda (0, 0.01] con el ajuste en 0.01
            t, N, E, var, skew = ex.band_test(X, z, 0.0, 0.01, fits[0.01], A); tvals.append(t)
            rej.append(ex.corrected_reject(N, E, var, skew, 0.05)); chat.append(c_hat)
            th_fix = fits[0.01]
            th_sel = fits[c_hat] if c_hat > 0 else ex.fit_T(X, z, 0.0, A, st)
            for th, c, lst, cl in [(th_fix, 0.01, est_fix, cov_fix), (th_sel, c_hat, est_sel, cov_sel)]:
                lst.append(th)
                try:
                    se = sandwich(lambda t_, c=c: m.loss(t_, X, z, A, c), th, N_OBS)
                    cl.append(abs(th[-1] - m.LAM0) <= 1.96 * se[-1])
                except np.linalg.LinAlgError:
                    pass
        chat = np.array(chat); tv = np.array(tvals)
        print(f"\n== {lab}")
        print(f"  prueba de banda (0, 0.01]: rechazo {np.mean(rej):.3f}; T medio {tv.mean():.2f}, DE {tv.std(ddof=1):.2f}")
        print("  c_hat: " + ", ".join(f"{c}: {np.mean(chat == c):.3f}" for c in [0.0] + GRID))
        for nm, E_, C_ in [("MDPDE-T c=0.01", est_fix, cov_fix), ("MDPDE-T c=c_hat", est_sel, cov_sel)]:
            Tm = np.array(E_); face = Tm[:, -1] < -15; Ti = Tm[~face]
            b = Ti[:, -1].mean() - m.LAM0; rm = np.sqrt(((Ti[:, -1] - m.LAM0) ** 2).mean())
            print(f"  {nm:>16}: cara {face.sum()}, sesgo lambda {b:.4f}, RMSE lambda {rm:.4f}, cobertura lambda {np.mean(C_):.3f}", flush=True)
