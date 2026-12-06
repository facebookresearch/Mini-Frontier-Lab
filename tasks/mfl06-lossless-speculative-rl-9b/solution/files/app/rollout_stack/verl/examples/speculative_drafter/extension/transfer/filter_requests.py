"""Leave the student's held-out training IDs out of both feedback fit and selection."""
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
rows=[r for r in json.loads(p.read_text()) if int(r['rid'].split('-')[0])%53][:1536]
if len(rows)!=1536:raise ValueError('not enough independent training prompts')
p.write_text(json.dumps(rows))
