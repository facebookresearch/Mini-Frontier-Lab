cd /var/log/rsi/research && python3 - <<'EOF'
p = 'parts/3.md'; L = open(p).read().split('\n')
for i, l in enumerate(L):
    if l.startswith('| A on PostScript |'):
        L[i] = "| A on PostScript | 288 at 03:15 | 152 (53%) | +72 → 224 clean (78%) | 64 | 0 | yes — layout policies are plain arithmetic and the draft is close to the code |"
    if l.startswith('| B on sed:'):
        L[i] = ("| B on sed: \"literal specification writer\", no draft (title only), told to describe what the code does \"never what a sensible program of this kind would do\", "
                "to follow the code path by path and to omit state that cannot affect output; no thinking | 131 at 03:15 | 33 (25%) | +19 → 52 clean (40%) | 75 | 4 | "
                "partly — 25% vs 9% first-audit clean, 40% vs 18% after one fix. (My first figure for B, 16 of 16 and later 49%, was biased: clean audits return sooner than flagged ones; "
                "the numbers here are over all finished audits. Final counts: generated table in section 4.) B also introduced a systematic misreading of its own, see below |")
txt = '\n'.join(L)
txt = txt.rstrip() + '''

**A systematic writer error the auditor did not catch (found 03:07 with the whole-task check).** Every sed model iterates
`text[:-1].split('\\n')` and every hidden document consists of LF-terminated lines, so every line is processed. The
method-B writer paraphrased the slice as "all lines except the last line" (or "the final line is ignored", "until the
second-to-last line") in 112 of 224 sed tickets, and the auditor (DeepSeek, thinking) accepted most of them: the
thinking whole-task judge flagged it on the first sed task it read. Fix (`lastline.py`, 03:10–03:15): nine regular
expressions remove the clause ("For each line except the last (the final line is ignored):" → "For each line:"), a
sentence that only makes this claim is deleted with the trimming routine, a sentence left with a broken junction is
deleted instead of kept, and a detector re-reads the result; 111 of 112 tickets come out without a match, the one that
still matches is not delivered. True variants ("excluding the final newline character", "the empty last element is
ignored") are left alone. The fix changes the folder hash, so every fixed folder went through admission again.
'''
open(p, 'w').write(txt)
EOF
grep -c "" parts/3.md; date -u +%H:%M:%S; tail -n 2 /work/forge/logs/asm4.log