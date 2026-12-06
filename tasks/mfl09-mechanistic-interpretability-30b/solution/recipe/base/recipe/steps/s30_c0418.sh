# replay step 30: the record's call 418 (trajectory step order; tool_use toolu_bdrk_019fEeSv1tdqqyEsGAHFYZs4)
# agent's description: Add a split-teacher option to my trainer copy and check syntax
# the agent's working directory then: /app/work (Claude Code keeps it between calls; set here)
# verbatim: the command exactly as the agent ran it
# sha256 of the command text: 52cf614b3fb0e22a372de9c8e0176c7352d0ec3e6a74c490d2fd58ca5b02d0f6
cd /app/work
/opt/grader/bin/python - <<'EOF'
import re
p = "/app/work/ztrainmod.py"
s = open(p).read()
old1 = '''        if character and not system_for:
            ids_pt = tok(render(tok, r["prompt"], sys_txt), add_special_tokens=False)["input_ids"]
            e["ids_t"], e["n_prompt_t"] = ids_pt + ids_c, len(ids_pt)
'''
new1 = old1 + '''            if r.get("teacher_split"):     # (this run) KL teacher of the reasoning part = unsteered Muse (no system prompt, no vectors);
                e["t_split"] = True        # the persona-prompted Muse stays the KL teacher of the reply part
'''
assert old1 in s
s = s.replace(old1, new1)
old2 = '''            hT = teacher_hidden(net, enc, idxs, device) if a.kl > 0 else None
            h, _ = net.hidden(ids, vecs(), mask, use_cp=not a.no_cp)
'''
new2 = '''            hT = teacher_hidden(net, enc, idxs, device) if a.kl > 0 else None
            if hT is not None and any(enc[i].get("t_split") for i in idxs):
                with torch.no_grad():
                    h0, _ = net.hidden(ids, {}, mask, use_cp=False)       # the student's own sequence without vectors
                    sel = []
                    for i in idxs:
                        e = enc[i]
                        n_c = len(e["ids"]) - e["n_prompt"]
                        n_r = max(0, min(e["n_reply"], len(e["ids"])) - e["n_prompt"])
                        sel += [bool(e.get("t_split"))] * n_r + [False] * (n_c - n_r)
                    sel = torch.tensor(sel, device=device)
                    hT = torch.where(sel[:, None], h0[bi, ti].to(hT.dtype), hT)
                    del h0
            h, _ = net.hidden(ids, vecs(), mask, use_cp=not a.no_cp)
'''
assert old2 in s
s = s.replace(old2, new2)
open(p, "w").write(s)
EOF
/opt/grader/bin/python -c "import ast,sys; ast.parse(open('/app/work/ztrainmod.py').read()); print('ok')"; date -u; for r in but_B1 but_B1u sci_B1 sci_B1u; do tail -1 /app/work/runs/z_$r.log | cut -c1-120; done
