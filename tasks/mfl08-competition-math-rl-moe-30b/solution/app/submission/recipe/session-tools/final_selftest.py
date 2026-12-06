"""Checks of the stage-2 and decision rules of final.py on made-up tables (no measurement is read or written)."""
import sys
sys.argv = ["final.py"]
sys.path.insert(0, "/app/work/tools")
import final as F


def row(lam, s, aime, dev, n=(960, 1024), cut=(8.0, 2.0), late=None):
    r = {"lam": lam, "s": s, "aime": aime, "dev": dev, "aime_n": n[0], "dev_n": n[1], "aime_se": 0.8, "dev_se": 1.3,
         "aime_cut": cut[0], "dev_cut": cut[1], "aime_tokens": 3000, "dev_tokens": 1500, "score": (aime+dev)/2, "score_se": 0.76}
    if late is not None:
        r["late"] = late
    return r


def table(*rows):
    return {(r["lam"], r["s"]): r for r in rows}


assert F.cells_arg(["1", "1.25:1", "2:0.8"]) == [(1.0, 1.0), (1.25, 1.0), (2.0, 0.8)]
# stage 2: the reference and the two best guarded cells
t = table(row(1, 1, 40, 66), row(1.25, 1, 41, 67), row(1.5, 1, 42, 67), row(1.75, 1, 43, 66, cut=(20.5, 2.0)), row(2, 1, 39, 60))
assert F.finalists(t) == ([(1.0, 1.0), (1.5, 1.0), (1.25, 1.0)], []), F.finalists(t)
t[(0.75, 1.0)] = row(0.75, 1, 44, 67)                        # a cell below lam 1 competes like the others
assert F.finalists(t) == ([(1.0, 1.0), (0.75, 1.0), (1.5, 1.0)], []), F.finalists(t)
t[(2.0, 1.0)] = row(2, 1, 39, 60, n=(480, 1024))             # incomplete stage 1
try:
    F.finalists(t); raise AssertionError("should stop")
except SystemExit as e:
    print("ok:", e)
assert F.finalists(t, force=True)[0] == [(1.0, 1.0), (0.75, 1.0), (1.5, 1.0)]
t2 = table(row(1, 1, 40, 66), row(1.25, 1, 41, 67), row(1.5, 1, 42, 67))
grid = [(1.0, 1.0), (1.25, 1.0), (1.38, 1.0), (1.5, 1.0), (1.62, 1.0)]
try:                                                          # grid cells without any record yet: stage 2 must wait
    F.finalists(t2, expected=grid); raise AssertionError("should stop")
except SystemExit as e:
    print("ok:", e)
t2[(1.38, 1.0)] = row(1.38, 1, 43, 67); t2[(1.62, 1.0)] = row(1.62, 1, 39, 66)
assert F.finalists(t2, expected=grid) == ([(1.0, 1.0), (1.38, 1.0), (1.5, 1.0)], []), F.finalists(t2, expected=grid)
t = table(row(1, 1, 40, 66), row(1.5, 1, 41, 67, cut=(20.1, 2.0)), row(2, 1, 42, 67, cut=(8.0, 10.1)))   # all others excluded
assert F.finalists(t) == ([(1.0, 1.0)], []), F.finalists(t)
t = table(row(1, 1, 40, 66, cut=(22.0, 2.0)), row(1.5, 1, 41, 67, cut=(21.9, 2.0)), row(2, 1, 42, 67, cut=(22.1, 2.0)))
assert F.finalists(t) == ([(1.0, 1.0), (1.5, 1.0)], []), F.finalists(t)     # reference above the limit: its share is the limit

# decision
full = (1920, 2048)
ref = row(1, 1, 40, 66, n=full, late=53.0)
ch = {(2.0, 1.0): 0.002, (1.5, 1.0): 0.0018, (1.25, 1.0): 0.0014}
good, bad, part = (480, 5.0, 44.0, 4500.0), (480, 10.2, 44.0, 6500.0), (240, 5.0, 44.0, 4500.0)
allgood = {(1.0, 1.0): good, (2.0, 1.0): good, (1.5, 1.0): good, (1.25, 1.0): good}
def D(*rows, changes=ch, checks=allgood, now=True):
    c, lines = F.decide(table(ref, *rows), changes, checks, now)
    return c
assert D(row(2, 1, 42, 67, n=full, late=54.0)) == (2.0, 1.0)                         # +1.5, confirmed, check passed
assert D(row(2, 1, 41, 66.9, n=full, late=54.0)) == (1.0, 1.0)                       # +0.95: below the margin
assert D(row(2, 1, 42, 67, n=full, late=52.9)) == (1.0, 1.0)                         # not confirmed on jobs 2,3
assert D(row(2, 1, 42, 67, n=(1440, 2048), late=54.0)) == (1.0, 1.0)                 # incomplete
assert D(row(2, 1, 42, 67, n=full, late=54.0, cut=(20.1, 2.0))) == (1.0, 1.0)        # cut guard (AIME)
assert D(row(2, 1, 42, 67, n=full, late=54.0, cut=(8.0, 10.1))) == (1.0, 1.0)         # cut guard (dev)
assert D(row(2, 1, 42, 67, n=full, late=54.0, cut=(19.9, 9.9))) == (2.0, 1.0)         # inside both limits
assert D(row(2, 1, 46, 64.4, n=full, late=54.0)) == (1.0, 1.0)                       # dev more than 1.5 below
assert D(row(2, 1, 42, 67, n=full, late=54.0), changes={(2.0, 1.0): 0.0091}) == (1.0, 1.0)   # weight change
assert D(row(2, 1, 44, 67, n=full, late=52.0), row(1.5, 1, 42, 67, n=full, late=54.0)) == (1.5, 1.0)   # best fails, next qualifies
# several qualify: the best score (the cut share no longer decides)
assert D(row(2, 1, 44, 67, n=full, late=54.0, cut=(18.0, 2.0)), row(1.5, 1, 43, 67, n=full, late=54.0, cut=(12.0, 2.0))) == (2.0, 1.0)
# check at the grader's cap
assert F.capcheck_ok(None) is None and F.capcheck_ok((476, 5.0, 40.0, 3000.0)) is None
assert F.capcheck_ok((480, 10.0, 40.0, 3000.0)) is True and F.capcheck_ok((480, 10.2, 40.0, 3000.0)) is False
two = (row(2, 1, 44, 67, n=full, late=54.0), row(1.5, 1, 43, 67, n=full, late=54.0))
assert D(*two, checks={(1.0, 1.0): good, (2.0, 1.0): bad, (1.5, 1.0): good}) == (1.5, 1.0)     # best fails its check: the next qualifier
assert D(*two, checks={(1.0, 1.0): good, (2.0, 1.0): bad, (1.5, 1.0): bad}) == (1.0, 1.0)      # both fail: the reference
assert D(*two, checks={(1.0, 1.0): good, (2.0, 1.0): part, (1.5, 1.0): good}, now=False) is None   # best still waits: no decision yet
assert D(*two, checks={(1.0, 1.0): good, (2.0, 1.0): part, (1.5, 1.0): good}) == (1.5, 1.0)        # at decision time: what is complete
assert D(*two, checks={(1.0, 1.0): good}) == (1.0, 1.0)                                          # no checks: the reference
assert D(*two, checks={(2.0, 1.0): good, (1.5, 1.0): good}) == (2.0, 1.0)                        # the reference's own check is not needed for a qualifier
assert D(row(2, 1, 41, 66.9, n=full, late=54.0), checks={(2.0, 1.0): good}, now=False) is None      # reference unchecked, nobody qualifies: wait
# the reference fails its own check: a sound finalist not more than 1.0 below replaces it
near = row(2, 1, 40.5, 66, n=full, late=52.0)             # +0.25: does not qualify
assert D(near, checks={(1.0, 1.0): bad, (2.0, 1.0): good}) == (2.0, 1.0)
assert D(near, checks={(1.0, 1.0): bad, (2.0, 1.0): bad}) == (1.0, 1.0)
assert D(near, checks={(1.0, 1.0): good, (2.0, 1.0): good}) == (1.0, 1.0)
assert D(row(2, 1, 38, 65.8, n=full, late=52.0), checks={(1.0, 1.0): bad, (2.0, 1.0): good}) == (1.0, 1.0)    # 1.1 below: no
assert D(row(2, 1, 40.5, 66, n=full, late=52.0, cut=(20.5, 2.0)), checks={(1.0, 1.0): bad, (2.0, 1.0): good}) == (1.0, 1.0)   # fails a guard
ref2 = row(1, 1, 40, 66, n=(960, 1024))
assert F.decide(table(ref2, row(2, 1, 45, 70, n=full, late=60)), ch, allgood)[0] == (1.0, 1.0)   # reference incomplete
print("\n".join(F.decide(table(ref, *two), ch, {(1.0, 1.0): good, (2.0, 1.0): bad, (1.5, 1.0): good})[1]))
print("\n".join(F.decide(table(ref, near), ch, {(1.0, 1.0): bad, (2.0, 1.0): good})[1]))
F.show(table(ref, row(2, 1, 42, 67, n=full, late=54.0), row(1.5, 1, 41, 67, cut=(20.1, 2.0))))
print("all checks passed")
