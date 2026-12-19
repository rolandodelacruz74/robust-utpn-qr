# Verificacion numerica de los Lemas 2 y 6 de mdpde_existence.tex
.libPaths(c("~/Rlib", .libPaths())); source("/home/claude/code/R/sim_functions.R")
## Lema A.2 (Material Suplementario): M / s^a >= 1/(1+a) en una malla de (lambda, a) (sigma = 1, la razon no depende de sigma)
ratio <- function(l, a) { k <- sqrt(1 + a)
  lM <- -(a / 2) * log(2 * pi) - 0.5 * log(1 + a) + pnorm(k * l, log.p = TRUE) - (1 + a) * pnorm(l, log.p = TRUE)
  ls <- if (l >= 0) dnorm(0, log = TRUE) - pnorm(l, log.p = TRUE) else logh(l)
  exp(lM - a * ls) }
G <- expand.grid(l = c(seq(-60, 10, by = 0.05)), a = c(0.05, 0.1, 0.25, 0.5, 1, 2, 5))
G$r <- mapply(ratio, G$l, G$a); G$bound <- 1 / (1 + G$a)
cat("Lema A.2: min (M/s^a - 1/(1+a)) =", signif(min(G$r - G$bound), 4), " (debe ser >= 0; tiende a 0 cuando lambda -> -inf)\n")
print(aggregate(cbind(min_ratio = r, bound) ~ a, G, min))
## Lema 4: limites de rho en r -> 0 e infinito (lambda0 = 0.75, sigma0 = 1)
lam0 <- 0.75; z <- seq(0, 40, by = 0.0005); f0 <- dnorm(z - lam0) / pnorm(lam0); dz <- 0.0005
rho <- function(r, a) { er <- r * exp(-r * z); M0 <- sum(f0^(1 + a)) * dz
  d <- sum(er^(1 + a) - (1 + 1 / a) * f0 * er^a + f0^(1 + a) / a) * dz
  A <- a / (1 + a) * d; B <- max(er^a - f0^a) + a / (1 + a) * (M0 - r^a / (1 + a)); if (B <= 0) 1 else A / (A + B) }
for (a in c(0.25, 1)) cat(sprintf("a=%.2f: rho(1e-3)=%.4f (limite 1/(1+a)=%.4f); rho(200)=%.4f (limite a/(1+a)^2=%.4f)\n",
   a, rho(1e-3, a), 1 / (1 + a), rho(200, a), a / (1 + a)^2))
for (r in c(1e-6, 1e-12, 1e-20)) cat(sprintf("a=0.25: rho(%g) = %.4f\n", r, rho(r, 0.25)))
## r grande con malla adaptada (z hasta 40/r con paso fino cerca de 0)
rho_big <- function(r, a) { zz <- c(seq(0, 50 / r, length.out = 200001), seq(50 / r, 40, length.out = 200001)[-1]); dzz <- diff(zz)
  mid <- (zz[-1] + zz[-length(zz)]) / 2; er <- r * exp(-r * mid); g0 <- dnorm(mid - lam0) / pnorm(lam0)
  M0 <- sum(g0^(1 + a) * dzz); d <- sum((er^(1 + a) - (1 + 1 / a) * g0 * er^a + g0^(1 + a) / a) * dzz)
  A <- a / (1 + a) * d; B <- r^a - (dnorm(lam0) / pnorm(lam0))^a + a / (1 + a) * (M0 - r^a / (1 + a)); A / (A + B) }
for (r in c(1e3, 1e5, 1e8)) cat(sprintf("a=0.25: rho(%g) ~ %.4f (cota inferior de u usada)\n", r, rho_big(r, 0.25)))
