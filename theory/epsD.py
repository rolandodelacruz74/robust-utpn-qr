# epsilon_D: mayor eps con kappa_U(eps)/kappa_L(eps) < r_D (Lema lem:D y Prop. prop:epsD de mdpde_regression.tex)
import numpy as np
from scipy.optimize import brentq
def ratio(e,a):
    c1=1-(1+a)**2*e/a; kL=(1-e*(1+a))/a
    km=(1/(1+a))*(a/((1+a)*c1))**a*((1+1/a)*(1-e))**(1+a); return (km-kL)/kL
def epsD(rD,a):
    top=min(a/(1+a)**2, 1/(1+a))*0.999999
    if ratio(top,a)<rD: return top
    return brentq(lambda e: ratio(e,a)-rD, 1e-12, top)
rng=np.random.default_rng(1); n=100000
x=rng.standard_normal(n)
designs={}
for pb,name in [(0.5,"binaria balanceada (p=0,5)"),(0.2,"binaria desbalanceada (p=0,2)"),(0.05,"binaria rara (p=0,05)")]:
    b=(rng.random(n)<pb).astype(float); designs[name]=(x,b)
epsE={0.1:{0.75:0.0199},0.25:{0.75:0.0532},0.5:{0.75:0.0750},1:{0.75:0.0582}}
print("Diseno del Estudio C: sigma0 = exp(-1 + 0.4 x - 0.3 b), x ~ N(0,1), b binaria; caras relevantes {b=0} y {b=1} (las caras en x extremos tienen razon de orden n)")
for name,(x,b) in designs.items():
    for a in [0.1,0.25,0.5,1]:
        w=np.exp(-a*(-1+0.4*x-0.3*b))   # sigma0^{-alpha}
        s0=w[b==0].sum(); s1=w[b==1].sum(); rD=min(s1/s0, s0/s1)
        print(f"{name:30s} alpha={a:4}: r_D={rD:6.3f}  eps_D={epsD(rD,a):.4f}  eps_E(lambda0=0.75)={epsE[a][0.75]:.4f}  -> umbral efectivo {min(epsD(rD,a),epsE[a][0.75]):.4f}")
