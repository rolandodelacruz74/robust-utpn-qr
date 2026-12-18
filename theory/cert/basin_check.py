# Comparacion rigurosa (bolas) entre el minimo local interior cercano a un punto dado (coordenadas lambda, log sigma)
# y el minimo en la cara. Uso: python3 basin_check.py eps t alpha lam0 logsig0
import sys
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import cert as C, lamregion as Lr
from flint import arb
l0, s0 = float(sys.argv[4]), float(sys.argv[5])
f = lambda p: float(Lr.H_interval(arb(p[0]), arb(p[1]))[0].mid())
r = minimize(f, [l0, s0], method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-15, 'maxiter': 5000})
Hi = Lr.H_interval(arb(r.x[0]), arb(r.x[1]))[0]
g = lambda a: float(C.point_eval(arb(a), arb(0))[0].mid())
rf = minimize_scalar(g, bounds=(0.05, 5), method='bounded', options={'xatol': 1e-13})
Fb = C.point_eval(arb(rf.x), arb(0))[0]
print(f"eps={sys.argv[1]} t={sys.argv[2]} alpha={sys.argv[3]}: interior (lambda, log sigma) = {r.x}, H = {Hi.str(12)}; "
      f"face r = {rf.x:.6f}, F = {Fb.str(12)}; H - F = {(Hi - Fb).str(5)}")
