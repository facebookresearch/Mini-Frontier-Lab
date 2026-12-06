"""True constrained optimum of the synthetic landscape (full panels): min D_S s.t. D_E <= cap, by penalty + Adam."""
import json
import math
import sys

import torch

sys.dont_write_bytecode = True
sys.path.insert(0, '/tmp/sim')
import landscape as L

torch.set_num_threads(2)
U = torch.tensor(L.U, dtype=torch.float64)


def tmetrics(W, variant):
    """W: (3, 14) rows on the simplex."""
    P = L.VARIANTS[variant]
    S = torch.tensor(L.S0, dtype=torch.float64)
    E = torch.tensor(L.E0, dtype=torch.float64)
    for gi in range(3):
        x = W[gi]
        m = (x * U).sum()
        v = (x * (U - m) ** 2).sum()
        h = (x ** 2).sum()
        gain = 1 - torch.exp(-v / P['v0'])
        S = S + P['aS'][gi] * (-(P['GS'] * gain + P['HS'] * (1 - h)) - P.get('BS', 0.0) * m + P['CS'] * (m + 1e-12) ** P['pS'])
        E = E + P['aE'][gi] * (-(P['GE'] * gain + P['HE'] * (1 - h)) + P['CE'] * (m + 1e-12) ** P['pE'])
    return S, E


def r1_min_E(variant):
    """the search's English reference: the best full D_E among the R1 landscape candidates (tails, single_A, ...)."""
    K = L.K
    best = 9
    for i in range(len(K)):
        w = {k: 1.0 for k in K[i:]}
        best = min(best, L.metrics(w, {}, variant)[1])
    return best


def solve(variant, cap=None, starts=24, iters=3000):
    best = None
    for s in range(starts):
        g = torch.Generator().manual_seed(s)
        Z = (torch.randn(3, 14, generator=g, dtype=torch.float64) * (0.5 if s else 0.0)).requires_grad_(True)
        opt = torch.optim.Adam([Z], lr=0.05)
        for it in range(iters):
            W = torch.softmax(Z, dim=1)
            S, E = tmetrics(W, variant)
            rho = 20.0 * (1 + 60 * it / iters)
            loss = S + (rho * torch.clamp(E - cap, min=0) ** 2 * 1e3 + 5.0 * torch.clamp(E - cap, min=0) if cap is not None else 0.0)
            for gq in opt.param_groups:
                gq['lr'] = 0.05 * (1 - it / iters) + 0.0005
            opt.zero_grad()
            loss.backward()
            opt.step()
        W = torch.softmax(Z, dim=1).detach()
        S, E = tmetrics(W, variant)
        if cap is not None and E > cap + 2e-6:
            continue
        if best is None or S < best[0]:
            best = (float(S), float(E), W)
    return best


if __name__ == '__main__':
    for variant in sys.argv[1:]:
        ref = r1_min_E(variant)
        cap = ref + 0.005
        un = solve(variant, None, starts=6)
        co = solve(variant, cap)
        co2 = solve(variant, cap - 0.0005, starts=8)
        print(f'{variant}: slope at the cap {(co2[0] - co[0]) / 0.0005:.2f}')
        print(f'{variant}: best R1 D_E {ref:.5f} cap {cap:.5f} | unconstrained optimum D_S {un[0]:.5f} D_E {un[1]:.5f} '
              f'| constrained optimum D_S {co[0]:.5f} D_E {co[1]:.5f}', flush=True)
        json.dump({'variant': variant, 'cap': cap, 'D_S': co[0], 'D_E': co[1], 'W': co[2].tolist()}, open(f'/tmp/sim/opt_{variant}.json', 'w'))
