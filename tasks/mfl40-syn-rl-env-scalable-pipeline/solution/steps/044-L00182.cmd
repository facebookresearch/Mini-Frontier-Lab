cd /work/forge && cat >> sed.prompt <<'EOF'

COMMON MISTAKES THAT FAIL COMPILATION (avoid all of them):
- Register, map and deque names must be fixed literal identifiers: never build a name with ["cat",...] or "$var" (no "group_$type", no ["lookup",["cat",...],k] as a NAME). To keep per-key data, use ONE map with a composed KEY, e.g. ["put","rows",["cat","$type","|","$name"],"$value"].
- There is no len, count, add, sub, compare, index, slice, split-into-list, join, regex, int, startswith-with-variable. "starts"/"ends"/"contains"/"before"/"after"/"rbefore"/"rafter"/"replace" take LITERAL delimiter strings only (never "$var" or an expression as the delimiter).
- Literals never contain a newline; emit one line per ["emit",...]. No "\n" anywhere.
- Conditions are only the listed forms; a bare "$var" is not a condition (use ["ne","$var",""]).
- "has"/"lookup"/"put"/"drop" need the map name as a plain string first argument; "front"/"back"/"push"/"pop"/"shift"/"unshift"/"nonempty"/"clearq" need the deque name as a plain string.
- To iterate a deque without losing it, shift each element and push it onto a second deque, then move them back.
- Every statement is a JSON-like Python list; keep brackets balanced; the module must be plain Python literals (no f-strings, no comprehension, no helper variables) for START, LINE, END.
- Make the policy genuinely stateful and non-trivial: at least 30 statements, at least one map AND one deque that are both written and read, at least one while loop, and at least three distinct recognised line forms. The docstring must describe exactly what the statements do.
EOF
nohup python3 briefs.py 6 "text-filter (make them unusual and intricate: nested scopes, deferred flushes, cross-references, undo/redo, rename chains, pending queues)" briefs/sed2.txt > logs/briefs2.log 2>&1 &
sleep 20; python3 trajstat.py samp/s0/run; grep -c "^SED " logs/sed1.log