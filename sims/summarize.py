# Resumen de results/*.npz.
# Clasificacion por replica y estimador: 'div' = fallo numerico o lambda_hat fuera de [-60, 10] (solo ocurre con 2TML-FS; las
# M-estimaciones viven en lambda in [-60, 60]); 'cara' = -60 <= lambda_hat < -15; 'int' = resto.
# Sesgo y RMSE sobre ajustes 'int'; cobertura sobre ajustes 'int' con EE finito; RMSE de cuantiles (x100, promedio sobre
# 42 puntos de referencia) sobre ajustes 'int' y 'cara' (excluye 'div').
import sys, glob
import numpy as np

NAMES = ["int", "x", "b", "lam"]

def classify(T):
    """T: (R, 4). Devuelve ok (no divergente), face, inn."""
    lam = T[:, 3]
    ok = np.all(np.isfinite(T), axis=1) & (lam >= -60 - 1e-9) & (lam <= 10)
    face = ok & (lam < -15); inn = ok & ~face
    return ok, face, inn

def summ(path):
    d = np.load(path); TH, SE, Q, CH, th0 = d["TH"], d["SE"], d["QMSE"], d["CH"], d["th0"]
    ests = list(d["ests"]); R = TH.shape[0]
    rows = []
    for i, e in enumerate(ests):
        T = TH[:, i]; ok, face, inn = classify(T)
        Ti = T[inn]; bias = Ti.mean(0) - th0; rmse = np.sqrt(((Ti - th0) ** 2).mean(0)); sd = Ti.std(0)
        S = SE[inn, i]; okc = np.all(np.isfinite(S), axis=1)
        cov = (np.abs(Ti[okc] - th0) <= 1.96 * S[okc]).mean(0)
        sem = np.median(S[okc], axis=0) / sd                     # EE mediano / DE de Monte Carlo
        qr = 100 * np.sqrt(np.mean(Q[ok, i], axis=0))
        rows.append(dict(est=e, fail=int((~ok).sum()), face=int(face.sum()), bias=bias, rmse=rmse, cov=cov, ncov=int(okc.sum()),
                         se_ratio=sem, q=qr))
    return d, rows, CH

def show(path):
    d, rows, CH = summ(path)
    print(f"\n=== {path}  n={int(d['n'])} R={int(d['R'])} theta0={d['th0']} cont={d['cont']}")
    print(f"{'est':>14} {'fail':>4} {'cara':>4} | sesgo x, b, lam | rmse x, b, lam | cob x, b, lam (n) | EE/DE x, b, lam | rmseQ x100 t=.1 .5 .9")
    for r in rows:
        print(f"{r['est']:>14} {r['fail']:4d} {r['face']:4d} | " + " ".join(f"{v:7.4f}" for v in r['bias'][1:]) + " | "
              + " ".join(f"{v:6.4f}" for v in r['rmse'][1:]) + " | " + " ".join(f"{v:.3f}" for v in r['cov'][1:]) + f" ({r['ncov']}) | "
              + " ".join(f"{v:.2f}" for v in r['se_ratio'][1:]) + " | " + " ".join(f"{v:.3f}" for v in r['q']))
    vals, cnt = np.unique(CH[np.isfinite(CH)], return_counts=True)
    print("   c_hat: " + ", ".join(f"{v:g}: {c}" for v, c in zip(vals, cnt)))

if __name__ == "__main__":
    for p in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "results/S[12]_*.npz")):
        show(p)
