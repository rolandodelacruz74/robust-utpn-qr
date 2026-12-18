# Eficiencia asintotica relativa (ARE) del MDPDE frente al MLE en la UTPN,
# en el modelo (epsilon = 0). Parametros por observacion: (l = log sigma, lambda).
# Homogeneo: V_dpd = j^{-1} k j^{-1}, V_mle = i^{-1}, en la escala t = z / sigma.
# Regresion (diseno del Estudio C): J = E[w A_j(X)], K = E[w^2 A_k(X)], w = sigma0(X)^{-alpha}.
import numpy as np
from scipy import integrate
from scipy.stats import norm

def score(t, lam):
    mills = norm.pdf(lam) / norm.cdf(lam)
    return np.array([-1.0 + t * (t - lam), (t - lam) - mills])

def dens(t, lam):
    return norm.pdf(t - lam) / norm.cdf(lam)

def mom(lam, power, outer=True):
    """int u u^T g^power dt (outer) o int u g^power dt."""
    lo, hi = 0.0, max(lam, 0.0) + 40.0 / np.sqrt(power)
    if outer:
        out = np.zeros((2, 2))
        for a in range(2):
            for b in range(a, 2):
                f = lambda t: score(t, lam)[a] * score(t, lam)[b] * dens(t, lam) ** power
                out[a, b] = out[b, a] = integrate.quad(f, lo, hi, limit=400, epsabs=1e-13)[0]
        return out
    return np.array([integrate.quad(lambda t: score(t, lam)[a] * dens(t, lam) ** power, lo, hi,
                                    limit=400, epsabs=1e-13)[0] for a in range(2)])

def jki(lam, alpha):
    j = mom(lam, 1 + alpha)
    xi = mom(lam, 1 + alpha, outer=False)
    k = mom(lam, 1 + 2 * alpha) - np.outer(xi, xi)
    i = mom(lam, 1.0)
    return j, k, i

def wq(p, lam):  # cuantil p de la normal truncada TPN(lam) en (0, inf)
    return lam + norm.ppf(norm.cdf(-lam) + p * norm.cdf(lam))

def grad_median(lam, h=1e-5):  # gradiente de log(-log y_0.5) = l + log w_0.5(lam)
    return np.array([1.0, (np.log(wq(0.5, lam + h)) - np.log(wq(0.5, lam - h))) / (2 * h)])

def blocks(X, m):
    n, p = X.shape
    A = np.zeros((n, p + 1, p + 1))
    A[:, :p, :p] = X[:, :, None] * X[:, None, :] * m[0, 0]
    A[:, :p, p] = A[:, p, :p] = X * m[0, 1]
    A[:, p, p] = m[1, 1]
    return A

if __name__ == "__main__":
    rng = np.random.default_rng(20261206)
    alphas = [0.1, 0.25, 0.5, 1.0]
    lams = [-1.0, 0.75, 3.0]
    print("ARE del MDPDE frente al MLE (modelo correcto). Valores = V_mle / V_dpd por coordenada.")
    print("\n(a) Homogeneo: l = log sigma, lambda, y log(-log) de la mediana de y")
    print(f"{'lambda0':>8} {'alpha':>6} {'l':>7} {'lambda':>7} {'mediana':>8}")
    for lam in lams:
        gm = grad_median(lam)
        for a in alphas:
            j, k, i = jki(lam, a)
            Vd = np.linalg.solve(j, np.linalg.solve(j, k).T)
            Vm = np.linalg.inv(i)
            print(f"{lam:8.2f} {a:6.2f} {Vm[0,0]/Vd[0,0]:7.3f} {Vm[1,1]/Vd[1,1]:7.3f} {gm@Vm@gm/(gm@Vd@gm):8.3f}")

    print("\n(b) Regresion, diseno del Estudio C: x ~ N(0,1), b ~ Bernoulli(p_b),")
    print("    sigma0 = exp(-1 + 0.4 x - 0.3 b); coordenadas (intercepto, x, b, lambda)")
    N = 200000
    for pb in [0.5, 0.05]:
        x = rng.standard_normal(N); b = (rng.random(N) < pb).astype(float)
        X = np.column_stack([np.ones(N), x, b]); s0 = np.exp(X @ np.array([-1.0, 0.4, -0.3]))
        print(f"  p_b = {pb}")
        print(f"{'lambda0':>8} {'alpha':>6} {'int':>7} {'x':>7} {'b':>7} {'lambda':>7}")
        for lam in lams:
            for a in alphas:
                j, k, i = jki(lam, a)
                w = s0 ** (-a)
                J = np.einsum('n,nij->ij', w, blocks(X, j)) / N
                K = np.einsum('n,nij->ij', w ** 2, blocks(X, k)) / N
                I = blocks(X, i).mean(axis=0)
                Vd = np.linalg.solve(J, np.linalg.solve(J, K).T)
                Vm = np.linalg.inv(I)
                r = np.diag(Vm) / np.diag(Vd)
                print(f"{lam:8.2f} {a:6.2f} " + " ".join(f"{v:7.3f}" for v in r))
