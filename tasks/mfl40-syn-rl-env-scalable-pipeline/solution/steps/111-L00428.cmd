cd /work/forge && python3 -c "
import sedlane, pslane
print(len(sedlane.SEDIO.split()), len(pslane.PSIO.split()))
print(pslane.PSIO)
"; grep -c "^SPEC " logs/spec2.log; date