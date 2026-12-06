"""Compare single-request seeded traces with a missing drafter to pristine stock."""
import json, sys
from pathlib import Path
import numpy as np
d=Path(sys.argv[1]);a,b=[json.loads((d/n).read_text()) for n in ("no_draft.json","no_draft_stock.json")]
assert len(a)==len(b)>0
assert all(x["ids"]==y["ids"] for x,y in zip(a,b))
t=sum(len(x["ids"]) for x in a)
err=max(float(np.abs(np.asarray(x["lp"])-y["lp"]).max()) for x,y in zip(a,b))
print("off/stock identical seeded token IDs:",t,"maximum absolute log-prob difference:",err,flush=True)
assert np.isfinite(err) and err<=2.e-6,err
