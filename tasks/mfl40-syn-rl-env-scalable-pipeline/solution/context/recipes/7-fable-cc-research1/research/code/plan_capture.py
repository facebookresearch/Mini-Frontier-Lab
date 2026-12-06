import sys,random,json
sys.path.insert(0,"/tests")
import verify
from verify import instances,propose,objective,with_target
verify.TIME_LIMIT=20      # the reference must be comfortably inside the 60 s limit
random.seed(938471)
costs=[];demo=None;notes=[]
for i,item in enumerate(instances()):
    try:
        if set(item)-{"name","input","witness","opt","impossible"}: raise ValueError("unexpected instance keys")
        inst=item["input"]
        if not isinstance(inst,dict) or "target" in inst: raise ValueError("instance must be a JSON object without a target key")
        plan=propose(inst);cost=objective(inst,plan)
        wcost=None
        if item.get("witness") is not None:
            try: wcost=objective(inst,item["witness"])
            except Exception: wcost=None
        if cost is None:
            # the reference found no plan: graded as infeasible only when the generator built it infeasible and has no witness
            if item.get("impossible") and wcost is None: target=None
            else: target="skip"
        else:
            target=cost
            # the planner must behave identically when the instance carries its target, and the contract must ignore it
            aug=with_target(inst,target); plan2=propose(aug); cost2=objective(aug,plan2)
            if cost2 is None or cost2>target: raise ValueError(f"Reference misses its own target when the instance carries it: {cost2} vs {target}")
            if objective(aug,plan)!=cost: raise ValueError("Contract does not ignore the target key")
            if wcost is not None and wcost<cost: notes.append(f"{i}: witness {wcost} beats reference {cost}")
        costs.append(target)
        if i==0:demo=dict(instance=with_target(inst,target) if target!="skip" else inst,plan=plan,cost=cost)
    except Exception as e:
        raise RuntimeError(f"case {i} {item.get('name','')}: {e}") from e
graded=[c for c in costs if c!="skip"]
if len(graded)<8 or sum(c is not None for c in graded)<6:
    raise ValueError("Require at least 8 graded instances, 6 of them feasible")
if len(set(json.dumps(c) for c in graded))<4: raise ValueError("Too few distinct scores")
if demo["plan"] is None or demo["cost"] is None: raise ValueError("The first instance must be feasible")
print(json.dumps(dict(objectives=costs,demo=demo,notes=notes),allow_nan=False))
