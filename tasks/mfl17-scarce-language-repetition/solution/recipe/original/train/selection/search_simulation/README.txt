CPU-only simulation used to compare two versions of the end-game search (selection/endgame.py) while the trainer was
still running and no GPU was free. Nothing here touches a real model or real text.

landscape.py   synthetic D_S / D_E / R_unseen as smooth functions of the per-group snapshot weights (several variants;
               subset panels see a perturbed landscape and a different level, as real document subsets do)
fake_worker.py speaks worker.py's job protocol and answers from landscape.py (run.sh copies it next to the endgame
               version under test as worker.py); SIM_FAIL injects job failures
run.sh         one simulated end game:  run.sh ENDGAME_FILE TAG VARIANT SEED [SEARCH_SEC] [nocomp]
opt.py         approximate constrained optimum of each landscape (reference for the "gap" column)
report.py      one line per simulated run
SUMMARY.txt    the comparison that decided the revision (version before: endgame_before_revision.py)

What the comparison can and cannot show: the landscapes are invented, so the numbers say nothing about the real
model. They test the search logic only: how far a fixed number of waves gets, what happens at the English cap, and
whether the confirmation round (R4) keeps the search result.
