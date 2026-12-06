cd /work/forge && python3 -c "
import numpy; print('numpy', numpy.__version__)
try:
    import scipy; print('scipy', scipy.__version__)
except Exception as e: print('no scipy')
try:
    import sklearn; print('sklearn', sklearn.__version__)
except Exception as e: print('no sklearn')
"; grep -c "^SPEC " logs/spec2.log; tail -2 logs/adm_ps1.log | cut -c1-400; python3 trajstat.py samp/s1/run | grep -v "{}" | grep -v resolve-sub; date