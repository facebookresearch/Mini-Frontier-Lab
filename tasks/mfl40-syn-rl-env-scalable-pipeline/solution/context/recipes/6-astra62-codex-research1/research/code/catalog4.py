from pathlib import Path
import re,random
r=Path('/app/context/recipes/2-astra62-codex/forge');r2=Path('/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge');root=Path('/tmp/forge')
rules={'brief1':['jq','synth','inverse','perf'],'brief2':['jq','inverse','synth','trigger'],'briefrepo':['perf','trigger','synth'],'briefdata':['perf','sql','xslt'],'briefplan':['synth','inverse','perf'],'briefops':['trigger','sql','jq'],'native-briefs':['synth','inverse'],'abi-cases':['perf','inverse','synth'],'catalog':['synth','sql','inverse','xslt']}
used={l.split('|')[0] for f in ['seeds1','seeds2'] for l in (root/f).read_text().splitlines()}
S=[]
rng=random.Random(3991)
for f,methods in rules.items():
    p=(r/f if f!='catalog' else r2/f)
    for l in p.read_text().splitlines():
        b=l.split('|')
        if len(b)<2 or b[0] in used or not re.fullmatch(r'[a-z][a-z0-9-]{2,56}',b[0]):continue
        if re.search(r'\b(?:exploit|attack|vulnerabilit\w*|bio\w+|dna|genetic|genome|pathogen|malware|weapon|intrusion|shellcode|missile|firearm)\b',l,re.I):continue
        m=rng.choice(methods);text=b[-1]
        if re.search(r'\b(XML|DocBook|TEI|XHTML|DITA|JATS|SVG)\b',text) and f!='briefplan':m='xslt'
        if re.search(r'\b(invert|recover|reconstruct|decode)\b',text,re.I) and f in ['brief1','brief2','catalog']:m='inverse'
        if f=='briefplan':m='synth'
        S.append((b[0],m,text));used.add(b[0])
rng.shuffle(S);(root/'wave4').write_text('\n'.join('|'.join(l) for l in S))
print(len(S))
