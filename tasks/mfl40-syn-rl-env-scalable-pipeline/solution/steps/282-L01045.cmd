cd /work/forge; cat reaudit.py | cut -c1-330; python3 -c "
import sys; sys.path.insert(0,'/work/forge'); import pslane; print(pslane.PSIO[:200])"