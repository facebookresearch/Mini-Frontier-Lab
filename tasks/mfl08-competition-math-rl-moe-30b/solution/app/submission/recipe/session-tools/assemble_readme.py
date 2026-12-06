"""assemble_readme.py OUT.md  -- README from notes/README.draft.md and the parts in notes/readme/.
@@NAME@@ is replaced by notes/readme/fill/NAME.md (stripped) when that file exists; LOG and REPRO are the section files.
Prints the placeholders that are still open and exits 1 if there are any."""
import re
import sys
from pathlib import Path

NOTES = Path("/app/work/notes")
fill = {p.stem: p.read_text().strip("\n") for p in (NOTES/"readme/fill").glob("*.md")}
fill["LOG"] = (NOTES/"readme/6a.md").read_text().rstrip("\n") + "\n" + (NOTES/"readme/6b.md").read_text().rstrip("\n")
fill["REPRO"] = (NOTES/"readme/78.md").read_text().rstrip("\n")
text = (NOTES/"README.draft.md").read_text()
for _ in range(4):
    text = re.sub(r"@@([A-Z0-9]+)@@", lambda m: fill.get(m[1], m[0]), text)
left = sorted(set(re.findall(r"@@([A-Z0-9]+)@@", text)))
Path(sys.argv[1]).write_text(text.rstrip("\n") + "\n")
print("wrote", sys.argv[1], len(text.splitlines()), "lines;", "open placeholders:", left or "none")
sys.exit(1 if left else 0)
