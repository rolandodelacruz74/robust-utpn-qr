# Conductor de la certificacion. Uso: python3 run_cert.py [eps] [t]
import sys, time
import numpy as np
from scipy.optimize import minimize_scalar
import cert as C

def check(cond, msg='verificacion fallida'):
    if not cond:
        raise RuntimeError(msg)

from flint import arb

al = C.ALPHA
# 1. F_up = H(r_hat, 0) (cota superior del minimo en la cara)
f = lambda a: float(C.point_eval(arb(a), arb(0))[0].mid())
r = minimize_scalar(f, bounds=(0.05, 5), method="bounded", options={"xatol": 1e-13})
F_ball = C.point_eval(arb(r.x), arb(0))[0]
F_up = F_ball.upper()
print(f"eps = {C.EPS.mid()}, t = {C.T.mid()}: r_hat = {r.x:.10f}, F_up = {F_up}")
# 2. constantes de exclusion
c1 = 1 - (1 + al) ** 2 * C.EPS / al
if al == 1:
    C0 = C.PHI0 / (1 - (C.LAM0 / arb(2).sqrt()).erfc() / 2)   # alpha = 1: I <= sup f0 = phi(0)/Phi(lambda0)
else:
    q = 1 / (1 - al)
    Kq = C.Kvec(q * (-C.LAM0), q * C.HALF)[0]
    C0 = (Kq / C.K00 ** q) ** (1 - al)
check(C0.is_finite() and c1 > 0)
Mplus = (C.CI * C0 + F_up) / c1                     # M > Mplus => H >= c1 M - CI C0 > F_up
s_big = ((1 + al) * Mplus) ** (1 / al)              # s > s_big => M >= s^al/(1+al) > Mplus
k = (1 + 1 / al) - 1 / (1 + al)
s_spread = (-F_up / k) ** (1 / al)                  # s < s_spread => H >= -k s^al > F_up
s_big = s_big.upper(); s_spread = s_spread.lower()
print(f"C0 = {C0}, M+ = {Mplus}, s_big = {s_big}, s_spread = {s_spread}")
consts = (s_spread, s_big, C0.upper(), Mplus)
u_max = float(((s_big / C.PHI0) ** 2 / 2).upper().mid()) * 1.001
a_max = float(s_big.mid()) * 1.001
u_sp = float((((s_spread / (2 * C.PHI0)) ** 2) / 2).lower().mid()) * 0.999
print(f"dominio: a <= {a_max:.4f}, u <= {u_max:.2f}; para a <= 0 basta u >= {u_sp:.5f}")
# verificaciones de los bordes del dominio
check(C0.is_finite())
check(C.PHI0 * (2 * arb(u_max)).sqrt() > s_big)  # u > u_max excluido para todo a
check(arb(a_max) > s_big)  # a > a_max excluido
check(2 * C.PHI0 * (2 * arb(u_sp)).sqrt() < s_spread)  # a <= 0, u < u_sp excluido

boxes = []
# a > 0
na = 40; nu = 30
aedges = np.linspace(0.0, a_max, na + 1)
uedges = np.concatenate([[0.0], np.geomspace(1e-8, u_max, nu)])
for i in range(na):
    for j in range(len(uedges) - 1):
        boxes.append((aedges[i], aedges[i + 1], uedges[j], uedges[j + 1]))
# lambda >= 0 (a <= 0): coordenadas (lambda, log sigma)
import lamregion as Lr
cM = Lr.TWO_PI ** (-al / 2) / (1 + al).sqrt()          # m_a(lambda) >= cM para lambda >= 0
sig_m = float(((cM / Mplus) ** (1 / al)).lower().mid()) * 0.999   # sigma < sig_m => M > M+ (excluido)
sig_M = float((2 * C.PHI0 / s_spread).upper().mid()) * 1.001       # sigma > sig_M => s < s_spread (excluido)
check(arb(sig_m) ** (-al) * cM > Mplus and 2 * C.PHI0 / arb(sig_M) < s_spread)
Lam = 10 + 20 / sig_m
tb = Lr.tail_bound(arb(Lam), arb(sig_m))
check(tb is not None and tb < -F_up, "cola lambda falla")
print(f"region lambda >= 0: sigma en [{sig_m:.4f}, {sig_M:.4f}], lambda en [0, {Lam:.1f}] (cola certificada)")
import numpy as np
lb = []
LE = np.linspace(0, Lam, 60); SE = np.linspace(np.log(sig_m), np.log(sig_M), 21)
check(LE[-1] == Lam and SE[0] == np.log(sig_m) and SE[-1] == np.log(sig_M))
sm_box = arb(SE[0]).exp().upper(); sM_box = arb(SE[-1]).exp().lower()
check(sm_box ** (-al) * cM > Mplus and 2 * C.PHI0 / sM_box < s_spread)
check(Lr.tail_bound(arb(Lam), sm_box) < -F_up)
for i in range(59):
    for j in range(20):
        lb.append((LE[i], LE[i + 1], SE[j], SE[j + 1]))
t1 = time.time()
okL = Lr.certify_lam(lb, F_up)
print(f"region lambda >= 0: {'CERTIFICADA' if okL else 'NO certificada'}; {Lr.stats}; {time.time()-t1:.0f}s", flush=True)
if not okL: print(Lr.failures[:20])
print(f"cajas iniciales: {len(boxes)}", flush=True)
t0 = time.time()
ok = C.certify(boxes, F_up, consts)
print(f"region a > 0: {'CERTIFICADA' if ok else 'NO certificada'}; {C.stats}; {time.time()-t0:.0f}s")
print(f"RESULTADO GLOBAL: {'CERTIFICADO' if (ok and okL) else 'NO certificado'}")
if not ok:
    print("fallas (primeras 20):", C.failures[:20])
