import sys,random,json
sys.path.insert(0,"/tests")
from verify import instances,propose,objective
random.seed(938471)
costs=[]
inputs=[]
plans=[]
witnesses=0
demo=None
for i,item in enumerate(instances()):
    try:
        inst=item["input"]; plan=propose(inst);cost=objective(inst,plan)
        if item.get("witness") is not None:
            witness_cost=objective(inst,item["witness"])
            if cost is None or cost>witness_cost:raise ValueError(f"Reference loses to planted witness {cost}, {witness_cost}")
            witnesses+=1
        if item.get("impossible") and cost is not None:raise ValueError("Declared infeasible fixture has a feasible plan")
        if "opt" in item and item["opt"] is not None and list(item["opt"])!=cost:raise ValueError(f"Independent objective {item['opt']} disagrees with reference {cost}")
        inputs.append(inst); plans.append(plan);costs.append(cost)
        if i==0:demo=dict(instance=inst,plan=plan,cost=cost)
    except Exception as e:
        raise RuntimeError(f"case {i} {item.get('name','')}: {e}") from e
if witnesses<4 or len(costs)<8 or sum(c is not None for c in costs)<5:
    raise ValueError("Require diverse feasible fixtures and four verified constructive witnesses")
for constant in [[], {}, 0, "", True, *[p for p in plans[:3] if p is not None]]:
    try:
        universal=all(objective(instance,constant)==bound for instance,bound in zip(inputs,costs))
    except Exception:
        universal=False
    if universal:raise ValueError("One constant example plan passes the entire corpus; vary inputs and verify real constraints")
print(json.dumps(dict(objectives=costs,demo=demo),allow_nan=False))
