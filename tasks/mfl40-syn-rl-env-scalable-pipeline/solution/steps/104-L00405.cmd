mkdir -p /var/log/rsi/research/parts && cat > /var/log/rsi/research/parts/1.md <<'EOF'
# Round 2 research report

Clock: started 00:53:56 UTC Nov 30 2026, 3 h limit. Running log: `NOTES.md`. Code: `code/` (README there).
All numbers below were measured in this run on this machine unless a source is named; where a number is missing
because a measurement did not finish, the text says so.

## 1. Recipes reviewed and what limited each

I read `CONTEXT.md`, the three round-1 reports and the code of recipes 5, 6 and 7 before writing anything.

| Recipe | Method in one line | Result on record (CONTEXT.md) | What limited it |
|---|---|---|---|
| 1 Fable+CC (context) | ticket + reference + fixture generator per brief; blind solves, own judge, ~330 instruction rewrites, 27B ranking | 58.7 (v2.3 est.), 56 (v2.4) | Hardness came mostly from rules the ticket did not state: its hardness screen selected under-specified tasks, so judge acceptance and 27B failure pulled against each other. |
| 2 astra+Codex | many families, review/repair loop, second-solution cross-check, mutation checks | 53.8/46.8 (v2.3 est.), 58 (v2.4) | Same tension; few 27B samples on the exact delivered versions; 400 reached only at minute 168. |
| 3 Opus+CC | one-call whole task, "HARD MODE" with >= 15 rules | 48 (v2.3), 52 (v2.4) | The judge accepts most tasks but the 27B solves most of them (12/17, 20/31 in its pilots). |
| 4 current solution | unattended re-run of the Nov 15 pipeline | 44 (v2.3), 58 (v2.4) | Prose tickets; hard tasks are the ones with gaps, clean tasks are easy. |
| 5 astra+Codex research 2 | public executable definition; Cython-compiled utility to be ported to pure Python (155 ports) + PostScript + SQLite | 115.9 / 145.8 / 130.9 (v2.3 est.) | Counted almost only through the token-limit ending, and on the ports that ending came after ~2.5 h per attempt; none of its own 27B attempts on ports had finished. Under v2.4 (4 h per attempt, 18 h grading wall, no verdict = 0) that family is exposed to the clock. |
| 6 astra+Codex research 1 | public Python model + own compilers to SQLite/jq/XSLT/sed/PostScript | 68.8 / 92.8 (v2.3 est.) | Judge accepted nearly all, but XSLT/SQL/jq were easy (111/118 dev attempts solved); only its 43 PostScript + 40 sed tasks counted (token-limit ending). ~80% of the delivery was spent on families that cannot count. |
| 7 Fable+CC research 1 | five ticket-writing methods side by side, per-case blind coverage, plan tasks | 56 (v2.3, all decided) | About half of its command-line tasks were rejected by the judge; plan tasks gave a quarter of the count from a tenth of the folders; last 25 minutes unused. |

What I took from this: (a) a public, normative, executable model shipped with the task is what makes the judge accept;
(b) with such a model the task is only hard when the *target* is hard for the 27B to write in (sed, PostScript; a port
of a large binary), not when the rules are intricate; (c) v2.4 punishes slow attempts, so I wanted the family whose
failed attempts end soonest; (d) nobody had checked the *prose* of a public-model task against its model, or checked
that the model's code is all live, and both turned out to matter (sections 2 and 3).

I reused recipe 6's two compilers (DSL -> GNU sed + Python model; Python subset -> PostScript) and its capture
scripts and prompts; everything else (briefs, lanes, packaging, effect probe, ticket writer/auditor, profile, near-duplicate
screen, assembly) was written in this run.
EOF
cd /work/forge && grep -c "^SPEC " logs/spec2.log; date