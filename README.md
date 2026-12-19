# robust-utpn-qr

Code and numerical results for

> de la Cruz, R. and Salinas, H. S. *Robust estimation for quantile regression of bounded outcomes near the exponential face: the UTPN log-log model.* Manuscript, 2026.

The scripts compute the minimum density power divergence estimator (MDPDE) and its truncated version (MDPDE-T) in the unit truncated positive normal (UTPN) regression model with log-log link. They also reproduce the following parts of the paper:

- the computer-assisted proofs (Propositions 8, 10 and 11);
- the numerical results of Sections 3 to 6;
- the simulation study of Section 7 (full results in Section K of the Supplementary Material) and the application of Section 8 (with the second application in Section L of the Supplementary Material);
- the two-step truncated maximum likelihood estimator 2TML-FS of Section J of the Supplementary Material.

Section, table and remark numbers refer to the current version of the paper and its Supplementary Material. Comments in some scripts are in Spanish.

## Requirements

Python 3.10 with `numpy` (2.2), `scipy` (1.15), `pandas` (2.3) and `mpmath` (1.3). The computer-assisted proofs use ball arithmetic from Arb through `python-flint` (0.9). `theory/verify_lemmas.R` uses R (≥ 4.2). The versions in parentheses are those used for the paper.

## Layout and usage

Each folder is run from inside itself, for example `cd theory/cert && python3 run_cert.py 0.0647 7.5 0.25`. The scripts in `sims/` import `theory/` through relative paths, and those in `app/` import `sims/`. Logs and results used in the paper are stored next to the scripts that produce them.

### Computer-assisted proofs (`theory/cert/`)

All computations use ball arithmetic with 128-bit precision (`ctx.prec = 128`). A run prints `CERTIFICADO` when every box is accepted. When the program does not certify, it prints `NO` or `fallas` and lists the first failing boxes. The logs of the runs used in the paper are in `theory/cert/rerun_20261217/`.

| Result | Command (from `theory/cert/`) | Output | Time |
|---|---|---|---|
| Proposition 8, ε_E(α; 0.75) > 0.019, 0.053, 0.074, 0.058 | `python3 run_epsE.py ALPHA EPS`, e.g. `python3 run_epsE.py 0.25 0.053` | `epsE_a*_eps*.log` | seconds each |
| Proposition 8, controls (expected to fail) | `run_epsE.py` with 0.0200, 0.0533, 0.0584 | `epsE_a*_eps0.0200.log`, … | seconds |
| Proposition 8, κ_U* ≤ 0.030, 0.032, 0.029 | `bash run_ck.sh` (calls `cert_kappa.py ALPHA EPS KBAR`) | `kappa_a*.log` | 30 s to 6 min |
| Proposition 10, upper bounds | `python3 run_cert.py EPS T ALPHA` for (0.0215, 10.3, 0.1), (0.0647, 7.5, 0.25), (0.136, 6.25, 0.5), (0.222, 5.8, 1), (0.1125, 0.001, 1) | `cap_a*_eps*.log` | under a minute each |
| Proposition 10, controls (expected to fail) | `run_cert.py 0.0645 7.5 0.25`; `run_cert.py 0.111 0.001 1` | `cap_a0.25_eps0.0645.log`, `control_a1_eps0.111_t0.001.log` | |
| Proposition 11, margin ≥ 0.02696 | `python3 cert_kcrit2.py 20000 4000 0.07` | `../cert_kcrit_eps007.log` | about 25 min |
| Supplementary Material, Section G, κ_U* uniform in λ0' ∈ [0.56, 0.75] | `bash run_ckT.sh 0.25 0.048 0.10 0.005`; `bash run_ckT.sh 0.5 0.070 0.08 0.005` | `ckT/a*_s_*.log` (76 strips) | minutes per strip |

`cert.py`, `lamregion.py` and `consts.py` are the modules of the proof of Proposition 10 (Section F of the Supplementary Material). The program `basin_check.py` compares an interior local minimum with the face minimum in ball arithmetic and was used to locate the competitors. Each log records the constants that Section F tabulates: m_E^up, the thresholds of the analytic exclusions, the compact domains and the number of boxes.

### Sections 3 to 6 (`theory/`)

The numerical computations of Sections 3 to 6 are done in floating point, except where noted.

- **Section 3:**
  - `epsE.py`: ε_E(α; λ0), Remark 2.
  - `verify_lemmas.R`: Lemma 4 and Lemma A.2 of the Supplementary Material.
  - `face_constants.py`: the constants I_α, κ_α and C_α of Theorem 3, the location t_+ and the maximizer of C_α in Remark 4.
  - `epsE_scaled.py` and `pm_rate.py`: Table A.1 of the Supplementary Material.
- **Section 4:**
  - `are.py`: asymptotic relative efficiency.
  - `epsD.py`: ε_D, Section 4.4.
  - `mc_sandwich.py`: Monte Carlo check of Theorem 7.
  - `if_check.py`: influence function, Corollary 2.
- **Section 5:**
  - `kappaU_sharp.py` and `epsD_sharp.py`: the sharp constant κ_U*, Section 5.3.
  - `pm_rate.py` and `pm_rate_ext.py`: point-mass thresholds of Section C.4 of the Supplementary Material.
  - `pm_mp50.py`: 50-digit checks of Sections C.4 and I of the Supplementary Material.
  - `pm_threshold.py` and `pm_check.py`: thresholds at the certified locations, row "numerical threshold at this t" of the table in Section F of the Supplementary Material.
- **Section 6:**
  - `trunc_are.py`: efficiency of the truncated estimators.
  - `epsE_trunc.py` and `trunc_DU.py`: existence and the uniform design condition for MDPDE-T, Remark 11.
  - `interior_check.py`, `interior_aggregate.py`, `interior_extra.py`, `interior_threshold.py` and `pop_trunc.py`: Remark 10 and Section G of the Supplementary Material.
  - `face_rate.py` and `face_diag.py`: Remark 7 and Remark D.3 of the Supplementary Material.
- **Section 6.7:** `excess_null.py`, `mc_excess.py` and `excess.py`: null distribution and Monte Carlo study of the band statistic.
- **Section J of the Supplementary Material (2TML-FS):**
  - `tml.py`, `tml1.py` and `tml_functional.py`: estimator and functionals.
  - `je_det.py`: expected Jacobian.
  - `qtau_contam.py` and `qtau/`: the Qτ start under contamination and its certified upper bound, `qtau/cert_major.py`.
  - `mc_tml1.py`, `mc_tml.py` and `mc_trunc.py`: Monte Carlo helpers.

### Simulation study (`sims/`, Section 7 and Section K of the Supplementary Material)

- `core.py` contains the estimators, the designs and the classification of near-face fits.
- `run_sim.py` runs S1 and S2, `run_extra.py` the MDPDE-T with α = 0.5, and `run_breakdown.py` runs S3. The list of jobs is in `jobs_all.txt`.
- The per-replicate results are stored in `results/*.npz` (25 MB), so that the summaries can be rebuilt without repeating the simulations.
- `summarize.py` and `make_tables.py` write `summary_*.txt` and `tables/*.tex`. The captions printed in the paper were edited after generation.
- `S3_face_threshold_sensitivity.csv` gives the sensitivity to the near-face threshold.
- `convergence_check/` contains the convergence check of Section I of the Supplementary Material: refits with the same seeds, the projected gradient and Nelder–Mead restarts (`conv_driver.py`, `conv_grad.py`, `conv_polish.py`, `conv2.py`, with the summaries in `*.csv`).

### Applications (`app/`, Section 8 and Section L of the Supplementary Material)

- `mockjurors.py` and `water.py` fit the estimators, run the band tests and the bootstrap, and write `results/*.json`. Both use `explore.py` for the design matrices.
- `mj_q_conditional.py` computes the quantiles below the ceiling (given z > ĉ) for the truncated fits and for the exponential fit of the maximum likelihood estimator.
- `make_app_tables.py` writes `tables/*.tex`. The conditional rows of the quantile table come from `mj_q_conditional.py`, and the captions printed in the paper were edited after generation.

## Data

| File | Source | Application |
|---|---|---|
| `app/mockjurors.csv` | `betareg` (`MockJurors`) | Confidence of mock jurors (Section 8) |
| `app/water.csv` | `unitquantreg` (`water`) | Access to piped water in Brazilian municipalities (Section L.2 of the Supplementary Material) |

## License

MIT (see `LICENSE`).
