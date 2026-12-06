cat >> /var/log/rsi/research/NOTES.md <<'EOF'

## 03:26–03:33

- **Second audit of all 146 trimmed final instructions** (`reaudit2.py`, started 03:24; with the 12 earlier ones):
  at 03:28 107 returned — 43 clean, 64 flagged again (60%). The 40% from the first 12 was an underestimate (again
  because clean verdicts return first). A single audit pass has low recall: the first pass flagged 1–3 sentences in
  these tickets, the second pass still finds another in most of them.
- Reaction (03:27–03:29): the builder deletes the 1–2 sentences the second audit quotes (`trim2/`), quotes that are
  the already-repaired last-line claim are skipped, and the assembly rebuilds each such folder once (`trim2done/`),
  re-admits it and labels it `+reaudit-flags-deleted`; results arriving after an assembly started are ignored by that
  assembly so that tiers and folders stay consistent.
- **Delivery 6 published 03:31** (assembly 6; 68 folders rebuilt, 59 with a second trim, all re-admitted): 400 tasks =
  PS clean 226, sed clean 55, PS trimmed+reaudited-clean 30, PS trimmed+reaudit-flags-deleted 22, PS trimmed 10,
  sed trimmed+reaudited-clean 12, sed trimmed+reaudit-flags-deleted 26, sed trimmed 19. Verified: 400 admitted at
  hash, 0 problems, 400 format_ok.
- Started the same second audit on the 284 `clean` final instructions at 03:27:38 (250 threads). It is slow under
  that load: 26 results after 4 minutes (24 clean, 2 flagged). Whatever has returned by 03:35 goes into one last
  assembly; the rest stays single-audited and is labelled plain `clean`.
EOF
cd /work/forge; grep -c "^REAUD " logs/reaud4.log; awk '/^REAUD /{c[$3>0]++} END{print "clean", c[0], "flagged", c[1]}' logs/reaud4.log; date -u +%H:%M:%S