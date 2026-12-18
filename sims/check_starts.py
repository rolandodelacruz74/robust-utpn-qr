# Verificacion (auditoria): fraccion de inicios LAD-Qtau con lambda_tilde <= -2.5 en S1 (lambda0 = -1, n = 100), en todas las
# replicas y en las replicas donde 2TML-FS diverge o termina en la cara. Reproduce el flujo aleatorio de run_sim.py.
import numpy as np, core as C, tml1 as A
from summarize import classify
d = np.load("results/S1_lam-1_n100.npz"); TH = d["TH"]; seed = int(d["seed"])
rng = np.random.default_rng(seed); lt = np.empty(1000)
for r in range(1000):
    X = C.design(100, rng); z = C.sample_z(X, C.BETA0, -1.0, rng)
    lt[r] = A.start(X, np.log(z))[1]
ok, face, inn = classify(TH[:, 6]); bad = ~ok | face
print("inicios con lambda~ <= -2.5: todas", np.mean(lt <= -2.5), " entre", bad.sum(), "divergentes o en la cara:", np.mean(lt[bad] <= -2.5),
      " entre las demas:", np.mean(lt[~bad] <= -2.5))
