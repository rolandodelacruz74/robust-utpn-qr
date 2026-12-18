import sys
from flint import arb
from cert_epsE import certify
a, e = float(sys.argv[1]), sys.argv[2]
ok, n = certify(a, arb(3) / 4, e)
print(f"alpha={a}: eps_E(alpha; 0.75) > {e}: {'CERTIFICADO' if ok else 'NO'} ({n} cajas en r)", flush=True)
