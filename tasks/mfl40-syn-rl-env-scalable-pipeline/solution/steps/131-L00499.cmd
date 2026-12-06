cd /work/forge && python3 - <<'EOF'
p='/work/forge/finalize.py'; s=open(p).read()
wb = '''WRITEB = """You write the behavioural specification of a line-oriented text filter from its NORMATIVE Python code. The code is the only source of truth. It may behave differently from what its names or its topic suggest (state that is stored but never used, loops that stop early, a queue popped from the unexpected end, conditions that look inverted, only the first occurrence handled): describe what the code actually does, never what a sensible program of this kind would do.

Work through the code in order:
1. the start of a document (what state exists);
2. each line: every branch in the order it is tested, with the exact condition (prefix, suffix, containment or equality tests with their literal strings), the exact pieces extracted (which delimiter, first or last occurrence, which side, what results when the delimiter is missing), the exact state change and the exact text emitted;
3. the end of the document, in order.
State every loop's stopping rule and the end from which every queue is consumed. If a piece of state is written but can never affect any output, leave it out entirely instead of describing it as if it mattered.

Rules: every sentence must be true for every possible input document; omit rather than guess; make no promises about the inputs; do not mention Python, sed, tests, or variable and function names; name the line forms in domain words; 200-420 words; Markdown, first line '# <Title>'. Output only the specification."""
'''
s = s.replace('def body_of(pub):', wb + 'def body_of(pub):', 1)
old = s[s.index("        txt, fin, _ = ask(PSWRITE if kind == 'ps' else WRITE,"):s.index("        tk = txt.strip()\n")]
new = '''        if kind == 'sed' and os.environ.get('SEDB'):
            txt, fin, _ = ask(WRITEB, 'TOPIC: ' + (old.strip().splitlines() or ['text filter'])[0][:120] + '\\n\\nNORMATIVE CODE:\\n```python\\n' + code + '\\n```\\n\\nWrite the specification now.', thinking=True, budget=1500, max_tokens=4500, temperature=0.3)
        else:
            txt, fin, _ = ask(PSWRITE if kind == 'ps' else WRITE, 'OLD DRAFT DESCRIPTION (may be inaccurate):\\n' + old + '\\n\\nNORMATIVE CODE:\\n```python\\n' + code + '\\n```\\n\\nWrite the new description now.', thinking=False, max_tokens=1600, temperature=0.3)
'''
s = s.replace(old, new)
s = s.replace("js(out, {'name': s, 'kind': kind, 'false': fs, 'hist': hist,", "js(out, {'name': s, 'kind': kind, 'method': 'B' if (kind == 'sed' and os.environ.get('SEDB')) else 'A', 'false': fs, 'hist': hist,")
open(p,'w').write(s)
EOF
python3 -c "
import sys; sys.path.insert(0,'/work/forge'); import finalize; print(len(finalize.WRITEB.split()))"; sed -n '/^def one/,/^        tk = txt.strip/p' finalize.py | cut -c1-210; grep -c "^SPEC " logs/spec2.log; date