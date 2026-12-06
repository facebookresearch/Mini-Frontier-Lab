"""Conservative error localization on arithmetic written by Muse, with exact integer checks."""
import re,math,collections
import mathteach
HEAD=' to=self<|message|>';SWITCH='<|eom|><|start|>assistant to=user<|message|>'
def observed(r):
    t=r['completion'];out=[]
    for m in mathteach.equations(t):
        try:gold=mathteach.val(m[1]);wrong=int(m[2].replace(',',''))
        except (ValueError,KeyError,SyntaxError,ZeroDivisionError):continue
        if gold==wrong or not 0<=gold<10**8:continue
        l=t[max(0,m.start(1)-18):m.start(1)].rstrip();rr=t[m.end(2):m.end(2)+22].lstrip()
        # Do not match a suffix of a fraction/expression, or the first operand of a continued right side.
        if re.search(r'(?:[0-9+×*/=^−\-]|\\(?:times|cdot|div|over)|\.|\{|\[)$',l):continue
        if re.match(r'(?:[=+×*/^−\-]|\\(?:times|cdot|div|over)|\.\d)',rr):continue
        # Drop equations explicitly offered as approximate/hypothetical checks or immediate negations.
        if re.search(r'(?i)(?:approx(?:imately)?|estimate|e\.g\.|if it were|suppose)\s*$',l):continue
        if re.match(r'(?i)(?:is wrong|is false|is incorrect|would be wrong|\?)',rr) or mathteach.incomplete(t[m.end(2):m.end(2)+32]):continue
        out.append((m.start(2),m.end(2),str(gold),m[2],m[1]))
    for a,b,g,w,expr in mathteach.operations(t):
        if int(g)!=int(w.replace(',','')):out.append((a,b,g,w,expr))
    return sorted(set(out))
def close_pos(comp):
    k=comp.rfind(SWITCH)
    return k+len(SWITCH) if k>=0 else None
def repair_prefix(r):
    co=r['completion'];k=close_pos(co);reason=co[:k-len(SWITCH)] if k is not None else co
    errors=[s for s in observed(r) if s[0]<len(reason)]
    if errors:
        pos=errors[0][0]
        return co[:pos],'verified_equation'
    # If the reasoning already contains the right result, a new final answer may fix either formatting or transcription.
    val=re.escape(r['answer']);tail=reason[-480:]
    if k and re.search(r'(?i)(?<![\w\d])'+val+r'(?![\w\d])',tail):
        return co[:k],'final_transcription'
    if not co.startswith(HEAD):return '', 'new_reasoning'
    # Preserve an authentic lead-in without conditioning on a chain of unresolved mistakes.
    raw=reason[len(HEAD):];lim=min(360,max(40,int(len(raw)*.26)))
    pts=[m.end() for m in re.finditer(r'(?<=[.!?])\s+|\n\n+',raw[:lim])]
    if pts:return HEAD+raw[:pts[-1]],'reasoning_restart'
    return HEAD,'reasoning_restart'
