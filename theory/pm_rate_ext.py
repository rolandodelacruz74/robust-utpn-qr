# Thresholds of Section C.4 of the Supplementary Material for alpha = 0.1 and 1 at lambda0 = 0.75 (same procedure as pm_rate.py).
from multiprocessing import Pool
import pm_rate
if __name__ == "__main__":
    with Pool(2) as p:
        for a, l, elo, ehi, ts in p.imap_unordered(pm_rate.threshold, [(0.1, 0.75), (1.0, 0.75)]):
            print(f"alpha={a} lambda0={l}: eps_pm in [{elo:.6g}, {ehi:.6g}]; t*/E_F(Z) = {ts}", flush=True)
