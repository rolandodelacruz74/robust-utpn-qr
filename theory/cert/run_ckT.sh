#!/bin/bash
# kappa_U^* uniforme en lambda0' in [0.56, 0.75] (MDPDE-T, c <= 0.02, diseno de referencia), por franjas.
# Uso: ./run_ckT.sh alpha eps kbar ancho
a=$1; e=$2; k=$3; w=$4
mkdir -p ckT_a$a
python3 -c "
import numpy as np
w=$w; lo=0.56
while lo < 0.75-1e-12:
    hi=min(lo+w,0.75); print(f'{lo:.4f} {hi:.4f}'); lo=hi
" | xargs -P 2 -L 1 bash -c 'LAM0_LO=$0 LAM0_HI=$1 python3 -u cert_kappa.py '"$a $e $k"' > ckT_a'"$a"'/s_$0_$1.log 2>&1'
grep -L CERTIFICADO ckT_a$a/*.log > ckT_a$a/fallas.txt
echo "franjas: $(ls ckT_a$a/s_*.log | wc -l), sin certificar: $(wc -l < ckT_a$a/fallas.txt)"
