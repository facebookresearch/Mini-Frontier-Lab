from live import *
from cohort import cohort
names=[('admitted','plotter-pad-terminal-ink'),('admitted','dial-annotation-component-docking'),('nrepairpool','resource-overlay-copy-directory'),('admitted','bus-mask-length-residues'),('admitted','channel-transition-rank-decoder')]
if __name__=='__main__':
    st=R/'native-cohort-staging';st.mkdir(exist_ok=True)
    for k in range(60):
        for d,s in names:
            if (R/d/s).is_dir() and not (st/s).is_dir():shutil.copytree(R/d/s,st/s)
        if len(list(st.iterdir()))==len(names):break
        time.sleep(3)
    cohort([p.name for p in st.iterdir()],2,'exact-native-font-proof',st)
