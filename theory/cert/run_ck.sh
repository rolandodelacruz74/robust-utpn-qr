#!/bin/bash
# Certificacion de kappa_U^* en eps = cota inferior tabulada (Tabla b:tab:bd), lambda0 = 3/4.
python3 -u cert_kappa.py 0.1  0.019 0.025 > ck_a0.1.log 2>&1 &
python3 -u cert_kappa.py 0.25 0.053 0.03  > ck_a0.25.log 2>&1
wait
python3 -u cert_kappa.py 0.5  0.074 0.032 > ck_a0.5.log 2>&1 &
python3 -u cert_kappa.py 1    0.058 0.029 > ck_a1.log 2>&1
wait
