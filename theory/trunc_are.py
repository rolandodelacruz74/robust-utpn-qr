# Eficiencia asintotica de los estimadores truncados en c (solo observaciones con z > c),
# frente al MLE completo, bajo el modelo. Modelo truncado: z - c | z > c ~ TPN con escala sigma_x
# y forma lambda'_x = lambda - c/sigma_x (escala t = z/sigma_x; a_x = c/sigma_x).
# Puntaje condicional: u_l = -1 + t(t - lambda) - a rho(lambda - a), u_lambda = (t - lambda) - rho(lambda - a).
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import norm

GL_X, GL_W = leggauss(400)
TMAX = 14.0

def rho(x):
    return np.exp(norm.logpdf(x) - norm.logcdf(x))

def mats(lam, a, alpha):
    """Para cada a (vector): S = P(t > a), y matrices condicionales j, k (DPD alpha) o i (alpha = 0)."""
    a = np.atleast_1d(a)
    lo = a[:, None]; hi = np.maximum(lam, 0.0) + TMAX
    t = lo + (hi - lo) * (GL_X[None, :] + 1) / 2
    w = (hi - lo) * GL_W[None, :] / 2
    lamc = lam - a[:, None]
    fc = norm.pdf(t - lam) / norm.cdf(lamc)            # densidad condicional en t > a
    S = norm.cdf(lam - a) / norm.cdf(lam)
    ul = -1 + t * (t - lam) - a[:, None] * rho(lamc)
    uk = (t - lam) - rho(lamc)
    U = np.stack([ul, uk], axis=-1)                     # (nx, nq, 2)
    def outer(pw):
        return np.einsum('nq,nqi,nqj->nij', w * fc ** pw, U, U)
    if alpha == 0:
        I = outer(1.0)
        return S, I, I
    j = outer(1 + alpha)
    xi = np.einsum('nq,nqi->ni', w * fc ** (1 + alpha), U)
    k = outer(1 + 2 * alpha) - np.einsum('ni,nj->nij', xi, xi)
    return S, j, k

def regress_V(X, s0, lam, c, alpha):
    """Varianza asintotica (por n) en regresion: J^{-1} K J^{-1}, con pesos por x."""
    a = c / s0
    S, j, k = mats(lam, a, alpha)
    p = X.shape[1]
    def big(m, wts):
        A = np.zeros((p + 1, p + 1))
        A[:p, :p] = np.einsum('n,ni,nj->ij', wts * m[:, 0, 0], X, X)
        A[:p, p] = A[p, :p] = np.einsum('n,ni->i', wts * m[:, 0, 1], X)
        A[p, p] = np.sum(wts * m[:, 1, 1])
        return A / X.shape[0]
    # escala: integrales en z = sigma t dan factores sigma^{-alpha} (J) y sigma^{-2 alpha} (K)
    J = big(j, S * s0 ** (-alpha)); K = big(k, S * s0 ** (-2 * alpha))
    Ji = np.linalg.inv(J)
    return Ji @ K @ Ji

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    N = 20000
    x = rng.standard_normal(N); b = (rng.random(N) < 0.5).astype(float)
    X = np.column_stack([np.ones(N), x, b]); beta0 = np.array([-1.0, 0.4, -0.3])
    s0 = np.exp(X @ beta0)
    print("Diseno del Estudio C (p_b = 0.5). ARE = V_MLE completo / V_estimador, por coordenada (int, x, b, lambda).")
    print("Umbral c en escala z = -log y: c = 0.01 corresponde a y > 0.990; sigma0(x) mediana ~ 0.32.")
    for lam in [-1.0, 0.75, 3.0]:
        Vm = regress_V(X, s0, lam, 0.0, 0)
        print(f"\nlambda0 = {lam}")
        print(f"{'estimador':>22} {'c':>6} {'P(z<c)':>7}   " + "  ".join(f"{n:>6}" for n in ["int", "x", "b", "lambda"]))
        for alpha in [0.0, 0.25]:
            for c in [0.0, 0.005, 0.01, 0.02, 0.05]:
                V = regress_V(X, s0, lam, c, alpha)
                pc = np.mean(1 - norm.cdf(lam - c / s0) / norm.cdf(lam))
                nm = ("MLE" if alpha == 0 else "MDPDE a=0.25") + (" truncado" if c > 0 else "")
                print(f"{nm:>22} {c:6.3f} {pc:7.4f}   " + "  ".join(f"{v:6.3f}" for v in np.diag(Vm) / np.diag(V)))
