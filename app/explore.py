# Exploracion de candidatos para la aplicacion del paper 2: MLE, MDPDE, prueba de banda y MDPDE-T con c_hat, 2TML-FS.
import sys, numpy as np, pandas as pd
sys.path.insert(0, "../sims")
import core as C, tml1 as A

def design(name):
    if name == "mockjurors":
        d = pd.read_csv("mockjurors.csv"); y = d.confidence.values
        v = (d.verdict == "three-option").astype(float).values; c = (d.conflict == "yes").astype(float).values
        X = np.column_stack([np.ones(len(y)), v, c, v * c]); lab = ["int", "three", "conflict", "three:conf"]
    elif name == "readingskills":
        d = pd.read_csv("readingskills.csv"); y = d.accuracy.values
        dy = (d.dyslexia == "yes").astype(float).values; iq = d.iq.values
        X = np.column_stack([np.ones(len(y)), dy, iq, dy * iq]); lab = ["int", "dyslexia", "iq", "dys:iq"]
    elif name == "water":
        d = pd.read_csv("water.csv"); y = d.phpws.values
        W = np.column_stack([d.mhdi, d.region, np.log(d["pop"])]); W = (W - W.mean(0)) / W.std(0, ddof=1)
        X = np.column_stack([np.ones(len(y)), W]); lab = ["int", "mhdi", "region", "lpop"]
    return X, -np.log(y), lab

def band_table(X, z, alpha, st, grid=C.GRID_C):
    prev = 0.0; rows = []
    for cj in grid:
        th = C.fit(X, z, alpha, cj, st)
        N, E, var, skew, se = C.band_stat(X, z, prev, cj, th, alpha)
        rej = C.reject(N, E, var, skew, 0.05 / len(grid))
        rows.append((prev, cj, N, E, (N - E) / np.sqrt(var), rej)); prev = cj
    return rows

if __name__ == "__main__":
    for name in sys.argv[1:]:
        X, z, lab = design(name); n = len(z)
        print(f"\n===== {name}: n={n}, p={X.shape[1]}; R(z)={np.mean(z**2)/np.mean(z)**2:.3f}; z<=0.04: {np.sum(z<=0.04)}, max z={z.max():.2f}")
        vals, cnt = np.unique(np.round(z, 6), return_counts=True); top = np.argsort(-cnt)[:3]
        print("  valores repetidos de z:", [(vals[i], cnt[i]) for i in top if cnt[i] > 1])
        rob = A.start(X, np.log(z)); st = C.starts(X, z, rob)
        for nm, al, c in [("MLE", 0, 0), ("MDPDE .25", .25, 0), ("MDPDE .5", .5, 0)]:
            th = C.fit(X, z, al, c, st)
            se = C.sandwich_se(X, z, al, c, th)[0] if th[-1] > -15 else np.full(len(th), np.nan)
            print(f"  {nm:10s} " + " ".join(f"{l}={v:7.3f}({s:.3f})" for l, v, s in zip(lab + ['lam'], th, se)))
        for al in (0.25, 0.5):
            print(f"  prueba de banda, alpha={al}:")
            for a, b, N, E, T, rj in band_table(X, z, al, st):
                print(f"    ({a:.4f},{b:.4f}]  N={N:4d}  E={E:7.2f}  T={T:6.2f}  {'RECHAZA' if rj else ''}")
            ch, th, se = C.select_c(X, z, al, st)
            print(f"  MDPDE-T alpha={al} c_hat={ch}: " + " ".join(f"{l}={v:7.3f}({s:.3f})" for l, v, s in zip(lab + ['lam'], th, se)))
        try:
            b, l, o = A.tml1_fs(X, z, steps=2, start_val=rob); s = A.sandwich_fs(X, z, b, l, o["wts"], o["h"], o["phistar"])
            print("  2TML-FS    " + " ".join(f"{lb}={v:7.3f}({e:.3f})" for lb, v, e in zip(lab + ['lam'], np.append(b, l), s)) + f"  rechazados={int(np.sum(o['wts']<1e-12))}")
        except Exception as e:
            print("  2TML-FS fallo:", e)
