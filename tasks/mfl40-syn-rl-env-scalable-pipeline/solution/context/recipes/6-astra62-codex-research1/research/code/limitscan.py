"""Flag potentially contradictory additional time/entry-point requirements in the public prose, separately from the fixed host contract."""
import re
def flags_body(m,raw):
    if m not in ('perf','proofscale','synth','inverse','levels','pareto','opt'):return []
    body=raw.split('Install an executable',1)[0]
    pat=re.compile(r'(?i)(?:\b\d+(?:\.\d+)?\s*(?:CPU[- ])?\s*(?:seconds?|milliseconds?|s)(?:\b|/)|(?:one|two|half a|a|thirty|fifteen)\s+(?:CPU\s+)?second\b)')
    ret=[]
    for ln in body.splitlines():
        if pat.search(ln) and re.search(r'under|must|time\s*[:<]|within|less than|<\s*(?:0\.|[123])|budget|within|runtime limit',ln,re.I):ret.append(ln.strip()[:540])
        elif re.search(r'(?:deliver|write|requested result:|produce|implement).{0,34}(?:module|function|script).{0,24}/work/model\.py',ln,re.I):ret.append(ln.strip()[:540])
    return ret
