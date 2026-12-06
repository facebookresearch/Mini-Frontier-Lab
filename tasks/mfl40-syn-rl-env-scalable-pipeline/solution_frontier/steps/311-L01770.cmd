cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
import re
pat=re.compile(r'(?:^|[-_])(?:rowhammer|weapon|malware|attack|shellcode|exploit|evasion|nuclear|genomic|virus|pathogen|viruses|dna|rna|ballistic|weaponry|munition|intrusion|ransomware|battlefield|missile|payload-injection|phishing|overflow-exploit|side-channel|vulnerability|privilege-escalation|firearm|artillery|warhead|bioweapon|toxin|gadget-chain)(?:s?[-_.]|s?$)',re.I)
for dr in ('cand','raw','legacy_write','modules','archive','stats'):
 print(dr,[x.name for x in Path(dr).iterdir() if pat.search(x.name)])
PY